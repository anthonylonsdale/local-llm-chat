using LocalLLMChat.Rag;

namespace LocalLLMChat.Services;

/// <summary>
/// On application start, ensure the vector store exists and ingest documents from RagDocs
/// if the index is empty. Logs progress to both ILogger and the server debug log.
/// </summary>
public class RagWarmupHostedService : IHostedService
{
    private readonly RagPipeline _pipeline;
    private readonly SqliteVecStore _store;
    private readonly RagConfig _config;
    private readonly ILogger<RagWarmupHostedService> _logger;
    private readonly IServerDebugLog _debugLog;
    private readonly IHostEnvironment _env;

    public RagWarmupHostedService(
        RagPipeline pipeline,
        SqliteVecStore store,
        RagConfig config,
        IServerDebugLog debugLog,
        ILogger<RagWarmupHostedService> logger,
        IHostEnvironment env)
    {
        _pipeline = pipeline;
        _store = store;
        _config = config;
        _debugLog = debugLog;
        _logger = logger;
        _env = env;
    }

    public async Task StartAsync(CancellationToken cancellationToken)
    {
        try
        {
            await _store.EnsureCreatedAsync(cancellationToken);
            var stats = await _store.GetStatsAsync(cancellationToken);
            if (stats.TotalChunks > 0)
            {
                _logger.LogInformation("RAG vector store already initialized ({Docs} docs, {Chunks} chunks)", stats.UniqueDocuments, stats.TotalChunks);
                _debugLog.Add("rag", $"Vector store ready: {stats.UniqueDocuments} docs / {stats.TotalChunks} chunks.");
                return;
            }

            var resolvedRoot = ResolvePath(_config.DocumentsRootPath);
            _logger.LogInformation("RAG vector store empty; ingesting documents from {Root}", resolvedRoot);
            _debugLog.Add("rag", $"Vector store empty. Starting warmup ingest from {resolvedRoot}...");
            var sw = System.Diagnostics.Stopwatch.StartNew();
            await _pipeline.IngestAsync(cancellationToken);
            sw.Stop();

            stats = await _store.GetStatsAsync(cancellationToken);
            _logger.LogInformation("RAG ingest complete: {Docs} docs, {Chunks} chunks in {Ms}ms", stats.UniqueDocuments, stats.TotalChunks, sw.ElapsedMilliseconds);
            _debugLog.Add("rag", $"Warmup ingest complete: {stats.UniqueDocuments} docs / {stats.TotalChunks} chunks in {sw.ElapsedMilliseconds}ms.");
        }
        catch (OperationCanceledException)
        {
            // Application is shutting down; no-op
        }
        catch (Exception ex)
        {
            _logger.LogError(ex, "RAG warmup ingest failed");
            _debugLog.Add("rag", $"Warmup ingest failed: {ex.Message}");
        }
    }

    public Task StopAsync(CancellationToken cancellationToken) => Task.CompletedTask;

    private string ResolvePath(string path)
    {
        if (path.StartsWith("~"))
        {
            var root = _env.ContentRootPath.TrimEnd(Path.DirectorySeparatorChar);
            return Path.Combine(root, path.TrimStart('~', '/', '\\'));
        }
        return path;
    }
}
