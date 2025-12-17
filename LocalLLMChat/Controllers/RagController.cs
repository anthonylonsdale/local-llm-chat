using LocalLLMChat.Rag;
using Microsoft.AspNetCore.Mvc;
using System.Diagnostics;

namespace LocalLLMChat.Controllers;

[Route("Rag")]
public class RagController : Controller
{
    private readonly RagPipeline _pipeline;
    private readonly SqliteVecStore _store;
    private readonly GgufEmbeddingGenerator _embedder;
    private readonly RagConfig _config;
    private readonly ILogger<RagController> _logger;

    public RagController(
        RagPipeline pipeline,
        SqliteVecStore store,
        GgufEmbeddingGenerator embedder,
        RagConfig config,
        ILogger<RagController> logger)
    {
        _pipeline = pipeline;
        _store = store;
        _embedder = embedder;
        _config = config;
        _logger = logger;
    }

    [HttpGet("")]
    [HttpGet("Index")]
    public async Task<IActionResult> Index(CancellationToken cancellationToken)
    {
        var stats = await _store.GetStatsAsync(cancellationToken);
        var docs = await _store.GetDocumentsAsync(cancellationToken);

        ViewBag.Stats = stats;
        ViewBag.Documents = docs;
        ViewBag.Config = _config;

        return View();
    }

    [HttpPost("Ingest")]
    public async Task<IActionResult> Ingest(CancellationToken cancellationToken)
    {
        try
        {
            var sw = Stopwatch.StartNew();
            await _pipeline.IngestAsync(cancellationToken);
            sw.Stop();

            var stats = await _store.GetStatsAsync(cancellationToken);
            return Ok(new {
                ok = true,
                message = $"Ingested {stats.TotalChunks} chunks from {stats.UniqueDocuments} documents",
                elapsedMs = sw.ElapsedMilliseconds,
                stats
            });
        }
        catch (Exception ex)
        {
            _logger.LogError(ex, "RAG ingestion failed");
            return StatusCode(500, new { ok = false, error = ex.Message });
        }
    }

    [HttpPost("Clear")]
    public async Task<IActionResult> Clear(CancellationToken cancellationToken)
    {
        try
        {
            await _store.ClearAsync(cancellationToken);
            return Ok(new { ok = true, message = "Vector store cleared" });
        }
        catch (Exception ex)
        {
            _logger.LogError(ex, "Failed to clear RAG store");
            return StatusCode(500, new { ok = false, error = ex.Message });
        }
    }

    [HttpGet("Stats")]
    public async Task<IActionResult> Stats(CancellationToken cancellationToken)
    {
        try
        {
            var stats = await _store.GetStatsAsync(cancellationToken);
            return Ok(stats);
        }
        catch (Exception ex)
        {
            _logger.LogError(ex, "Failed to get RAG stats");
            return StatusCode(500, new { error = ex.Message });
        }
    }

    [HttpGet("Documents")]
    public async Task<IActionResult> Documents(CancellationToken cancellationToken)
    {
        try
        {
            var docs = await _store.GetDocumentsAsync(cancellationToken);
            return Ok(docs);
        }
        catch (Exception ex)
        {
            _logger.LogError(ex, "Failed to get RAG documents");
            return StatusCode(500, new { error = ex.Message });
        }
    }

    [HttpGet("Document/{sourceId}")]
    public async Task<IActionResult> Document(string sourceId, CancellationToken cancellationToken)
    {
        try
        {
            var chunks = await _store.GetChunksForDocumentAsync(sourceId, cancellationToken);
            return Ok(new { sourceId, chunks });
        }
        catch (Exception ex)
        {
            _logger.LogError(ex, "Failed to get document chunks");
            return StatusCode(500, new { error = ex.Message });
        }
    }

    [HttpPost("TestSearch")]
    public async Task<IActionResult> TestSearch([FromBody] TestSearchRequest request, CancellationToken cancellationToken)
    {
        try
        {
            var sw = Stopwatch.StartNew();

            // Generate embedding for query
            var queryVector = await _embedder.EmbedAsync(request.Query, cancellationToken);

            // Search
            var results = await _store.SearchAsync(queryVector, request.TopK ?? _config.TopK, cancellationToken);

            sw.Stop();

            var hits = results.Select(r => new RagSearchHit
            {
                SourceId = r.chunk.SourceId,
                ChunkIndex = r.chunk.ChunkIndex,
                Text = r.chunk.Text.Length > 500 ? r.chunk.Text[..500] + "..." : r.chunk.Text,
                Score = r.score
            }).ToList();

            return Ok(new RagSearchResult
            {
                Query = request.Query,
                Hits = hits,
                SearchTimeMs = sw.ElapsedMilliseconds
            });
        }
        catch (Exception ex)
        {
            _logger.LogError(ex, "Test search failed");
            return StatusCode(500, new { error = ex.Message });
        }
    }
}

public class TestSearchRequest
{
    public string Query { get; set; } = string.Empty;
    public int? TopK { get; set; }
}
