using LocalLLMChat.Services;
using LocalLLMChat.Rag.DocumentLoaders;
using System.Text;
using System.Threading;
using System.IO;
using System.Linq;

namespace LocalLLMChat.Rag;

public class RagPipeline
{
    private readonly RagConfig _config;
    private readonly TextChunker _chunker;
    private readonly GgufEmbeddingGenerator _embedder;
    private readonly SqliteVecStore _store;
    private readonly ILlmService _llmService;
    private readonly IEnumerable<ITextDocumentLoader> _loaders;
    private readonly PromptBuilder _promptBuilder;
    private readonly ILogger<RagPipeline> _logger;
    private readonly SemaphoreSlim _ingestLock = new(1, 1);
    private bool _indexReady;
    private readonly IHostEnvironment _env;
    private readonly IServerDebugLog _debugLog;

    public RagPipeline(
        RagConfig config,
        TextChunker chunker,
        GgufEmbeddingGenerator embedder,
        SqliteVecStore store,
        ILlmService llmService,
        IEnumerable<ITextDocumentLoader> loaders,
        PromptBuilder promptBuilder,
        ILogger<RagPipeline> logger,
        IHostEnvironment env,
        IServerDebugLog debugLog)
    {
        _config = config;
        _chunker = chunker;
        _embedder = embedder;
        _store = store;
        _llmService = llmService;
        _loaders = loaders;
        _promptBuilder = promptBuilder;
        _logger = logger;
        _env = env;
        _debugLog = debugLog;
    }

    public async Task IngestAsync(CancellationToken cancellationToken = default)
    {
        var root = ResolvePath(_config.DocumentsRootPath);
        Directory.CreateDirectory(root);

        await _store.EnsureCreatedAsync(cancellationToken);

        var allChunks = new List<DocumentChunk>();
        foreach (var loader in _loaders)
        {
            foreach (var (sourceId, sourcePath, text) in loader.LoadAll(root))
            {
                var chunks = _chunker.Chunk(sourceId, sourcePath, text);
                allChunks.AddRange(chunks);
            }
        }

        if (allChunks.Count == 0)
        {
            _logger.LogWarning("No documents found under {Root}", root);
            return;
        }

        var texts = allChunks.Select(c => c.Text).ToList();
        var vectors = await _embedder.EmbedBatchAsync(texts, cancellationToken);
        await _store.UpsertAsync(allChunks, vectors, cancellationToken);
        _logger.LogInformation("Ingested {Count} chunks into vector store.", allChunks.Count);
        _indexReady = true;
    }

    public async Task<RagResult> AskAsync(string question, CancellationToken cancellationToken = default)
    {
        await EnsureIndexedAsync(cancellationToken);

        var queryVec = await _embedder.EmbedAsync(question, cancellationToken);
        var results = await _store.SearchAsync(queryVec, _config.TopK, _config.MinSimilarityThreshold, cancellationToken);

        var prompt = _promptBuilder.Build(question, results);

        // Verbose debug log: exact chunks (file, chunk idx, score) used for this query
        if (results.Count > 0)
        {
            var lines = results.Take(20).Select(r =>
                $"{Path.GetFileName(string.IsNullOrEmpty(r.chunk.SourceId) ? r.chunk.SourcePath : r.chunk.SourceId)} chunk #{r.chunk.ChunkIndex} score {r.score:F4}");
            _debugLog.Add("rag", $"Retrieved {results.Count} chunks for query \"{question}\": {string.Join(" | ", lines)}");
        }
        else
        {
            _debugLog.Add("rag", $"No RAG chunks found for query \"{question}\"");
        }

        var answer = await _llmService.GenerateResponseAsync(prompt, cancellationToken);

        var preview = BuildPreview(results);

        // Return only the single most relevant document (results are already sorted by score descending)
        var topResult = results.FirstOrDefault();
        var sources = topResult.chunk != null
            ? new List<RagSource>
            {
                new RagSource
                {
                    SourceId = topResult.chunk.SourceId,
                    ChunkIndex = topResult.chunk.ChunkIndex,
                    SourcePath = topResult.chunk.SourcePath,
                    Score = topResult.score
                }
            }
            : new List<RagSource>();

        _debugLog.Add("rag", $"Retrieved {results.Count} chunks for query \"{question}\". Top: {SummarizeResults(results)}");

        return new RagResult
        {
            Answer = answer,
            Sources = sources,
            DebugContextPreview = preview
        };

        static string SummarizeResults(IReadOnlyList<(DocumentChunk chunk, float score)> list)
        {
            if (list.Count == 0) return "none";
            return string.Join(", ",
                list.Take(5).Select(r =>
                    $"{Path.GetFileName(string.IsNullOrEmpty(r.chunk.SourceId) ? r.chunk.SourcePath : r.chunk.SourceId)}#{r.chunk.ChunkIndex}(score {r.score:F3})"));
        }
    }

    private static string BuildPreview(IReadOnlyList<(DocumentChunk chunk, float score)> results)
    {
        var sb = new StringBuilder();
        foreach (var (chunk, score) in results)
        {
            sb.AppendLine($"[{chunk.SourceId} #{chunk.ChunkIndex}] (score {score:F4})");
            sb.AppendLine(chunk.Text);
            sb.AppendLine();
        }
        return sb.ToString();
    }

    private string ResolvePath(string path)
    {
        if (path.StartsWith("~"))
        {
            var root = _env.ContentRootPath.TrimEnd(Path.DirectorySeparatorChar);
            return Path.Combine(root, path.TrimStart('~', '/', '\\'));
        }
        return path;
    }

    private async Task EnsureIndexedAsync(CancellationToken cancellationToken)
    {
        await _store.EnsureCreatedAsync(cancellationToken);
        var stats = await _store.GetStatsAsync(cancellationToken);
        if (stats.TotalChunks > 0 && _indexReady) return;

        await _ingestLock.WaitAsync(cancellationToken);
        try
        {
            stats = await _store.GetStatsAsync(cancellationToken);
            if (stats.TotalChunks == 0)
            {
                _logger.LogInformation("Vector store empty; ingesting documents from {Root}", _config.DocumentsRootPath);
                await IngestAsync(cancellationToken);
            }

            stats = await _store.GetStatsAsync(cancellationToken);
            _indexReady = stats.TotalChunks > 0;
            if (_indexReady)
            {
                _debugLog.Add("rag", $"Vector store ready: {stats.UniqueDocuments} docs / {stats.TotalChunks} chunks");
            }
        }
        finally
        {
            _ingestLock.Release();
        }
    }
}
