using LocalLLMChat.Rag;
using LocalLLMChat.Rag.DocumentLoaders;
using System.IO;
using System.Linq;
using System.Threading;
using PdfDocument = UglyToad.PdfPig.PdfDocument;

namespace LocalLLMChat.Services;

/// <summary>
/// Production RAG implementation backed by the on-disk SQLite vector store.
/// This loads documents from RagDocs, chunks them, embeds with the configured GGUF model,
/// and serves real similarity search results to the chat pipeline.
/// </summary>
public class RagVectorService : IRagService
{
    private readonly RagConfig _config;
    private readonly TextChunker _chunker;
    private readonly GgufEmbeddingGenerator _embedder;
    private readonly SqliteVecStore _store;
    private readonly IEnumerable<ITextDocumentLoader> _loaders;
    private readonly ILogger<RagVectorService> _logger;
    private readonly IHostEnvironment _env;
    private readonly SemaphoreSlim _ingestLock = new(1, 1);
    private bool _indexReady;

    public RagVectorService(
        RagConfig config,
        TextChunker chunker,
        GgufEmbeddingGenerator embedder,
        SqliteVecStore store,
        IEnumerable<ITextDocumentLoader> loaders,
        ILogger<RagVectorService> logger,
        IHostEnvironment env)
    {
        _config = config;
        _chunker = chunker;
        _embedder = embedder;
        _store = store;
        _loaders = loaders;
        _logger = logger;
        _env = env;
    }

    public async Task<IEnumerable<RagDocument>> SearchAsync(string query, int topK = 5, CancellationToken cancellationToken = default)
    {
        await EnsureIndexedAsync(cancellationToken);

        var queryVector = await _embedder.EmbedAsync(query, cancellationToken);
        var results = await _store.SearchAsync(queryVector, topK, _config.MinSimilarityThreshold, cancellationToken);

        return results.Select(r => new RagDocument
        {
            Id = r.chunk.ChunkId,
            Content = TrimForContext(r.chunk.Text),
            RelevanceScore = r.score,
            Metadata = new Dictionary<string, string>
            {
                { "sourceId", r.chunk.SourceId },
                { "sourcePath", r.chunk.SourcePath },
                { "chunkIndex", r.chunk.ChunkIndex.ToString() },
                { "ingestedAt", r.chunk.IngestedAt.ToString("o") }
            }
        }).ToList();
    }

    public async Task AddDocumentAsync(string content, Dictionary<string, string>? metadata = null, CancellationToken cancellationToken = default)
    {
        await _store.EnsureCreatedAsync(cancellationToken);
        var sourceId = metadata?.GetValueOrDefault("source") ?? $"inline-{Guid.NewGuid():N}";
        var sourcePath = metadata?.GetValueOrDefault("path") ?? sourceId;

        var chunks = _chunker.Chunk(sourceId, sourcePath, content);
        if (!chunks.Any())
        {
            _logger.LogWarning("No chunks created for inline document {SourceId}", sourceId);
            return;
        }

        var vectors = await _embedder.EmbedBatchAsync(chunks.Select(c => c.Text).ToList(), cancellationToken);
        await _store.UpsertAsync(chunks, vectors, cancellationToken);
        _indexReady = true;

        _logger.LogInformation("Added document {SourceId} as {ChunkCount} chunks", sourceId, chunks.Count);
    }

    public async Task AddDocumentFromFileAsync(string filePath, CancellationToken cancellationToken = default)
    {
        if (!File.Exists(filePath))
        {
            throw new FileNotFoundException($"File not found: {filePath}");
        }

        string content;
        if (filePath.EndsWith(".pdf", StringComparison.OrdinalIgnoreCase))
        {
            content = ExtractPdfSafely(filePath) ?? string.Empty;
        }
        else
        {
            content = await File.ReadAllTextAsync(filePath, cancellationToken);
        }

        await AddDocumentAsync(content, new Dictionary<string, string>
        {
            { "source", Path.GetFileName(filePath) },
            { "path", filePath }
        }, cancellationToken);
    }

    public async Task ClearAsync(CancellationToken cancellationToken = default)
    {
        await _store.ClearAsync(cancellationToken);
        _indexReady = false;
    }

    public async Task<int> GetDocumentCountAsync(CancellationToken cancellationToken = default)
    {
        await _store.EnsureCreatedAsync(cancellationToken);
        var stats = await _store.GetStatsAsync(cancellationToken);
        return stats.UniqueDocuments;
    }

    private async Task EnsureIndexedAsync(CancellationToken cancellationToken)
    {
        await _store.EnsureCreatedAsync(cancellationToken);
        var stats = await _store.GetStatsAsync(cancellationToken);
        if (_indexReady && stats.TotalChunks > 0) return;

        await _ingestLock.WaitAsync(cancellationToken);
        try
        {
            stats = await _store.GetStatsAsync(cancellationToken);
            if (stats.TotalChunks > 0)
            {
                _indexReady = true;
                return;
            }

            await IngestAllAsync(cancellationToken);
            stats = await _store.GetStatsAsync(cancellationToken);
            _indexReady = stats.TotalChunks > 0;
        }
        finally
        {
            _ingestLock.Release();
        }
    }

    private async Task IngestAllAsync(CancellationToken cancellationToken)
    {
        var root = ResolvePath(_config.DocumentsRootPath);
        Directory.CreateDirectory(root);

        _logger.LogInformation("Building RAG vector index from {Root}", root);

        var allChunks = new List<DocumentChunk>();
        foreach (var loader in _loaders)
        {
            foreach (var (sourceId, sourcePath, text) in loader.LoadAll(root))
            {
                cancellationToken.ThrowIfCancellationRequested();
                var chunks = _chunker.Chunk(sourceId, sourcePath, text);
                allChunks.AddRange(chunks);
            }
        }

        if (!allChunks.Any())
        {
            _logger.LogWarning("No documents found under {Root}; RAG index remains empty.", root);
            return;
        }

        var vectors = await _embedder.EmbedBatchAsync(allChunks.Select(c => c.Text).ToList(), cancellationToken);
        await _store.UpsertAsync(allChunks, vectors, cancellationToken);

        _logger.LogInformation("RAG ingest complete: {Docs} docs, {Chunks} chunks", allChunks.Select(c => c.SourceId).Distinct().Count(), allChunks.Count);
    }

    private string TrimForContext(string text)
    {
        if (string.IsNullOrWhiteSpace(text)) return text;
        var max = Math.Max(256, _config.MaxContextChars);
        return text.Length <= max ? text : text[..max] + "...";
    }

    private string ResolvePath(string path)
    {
        if (string.IsNullOrEmpty(path)) return path;

        if (path.StartsWith("~"))
        {
            var root = _env.ContentRootPath.TrimEnd(Path.DirectorySeparatorChar);
            return Path.Combine(root, path.TrimStart('~', '/', '\\'));
        }
        return path;
    }

    private static string? ExtractPdfSafely(string path)
    {
        try
        {
            var sb = new System.Text.StringBuilder();
            using var doc = PdfDocument.Open(path);
            foreach (var page in doc.GetPages())
            {
                sb.AppendLine($"[Page {page.Number}]");
                sb.AppendLine(page.Text);
                sb.AppendLine();
            }
            return sb.ToString();
        }
        catch
        {
            return null;
        }
    }
}
