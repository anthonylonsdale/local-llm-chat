using LocalLLMChat.Rag;
using Microsoft.AspNetCore.Mvc;
using System.Diagnostics;
using System.IO;

namespace LocalLLMChat.Controllers;

[Route("Rag")]
public class RagController : Controller
{
    private readonly RagPipeline _pipeline;
    private readonly SqliteVecStore _store;
    private readonly GgufEmbeddingGenerator _embedder;
    private readonly RagConfig _config;
    private readonly ILogger<RagController> _logger;
    private readonly IHostEnvironment _env;

    public RagController(
        RagPipeline pipeline,
        SqliteVecStore store,
        GgufEmbeddingGenerator embedder,
        RagConfig config,
        ILogger<RagController> logger,
        IHostEnvironment env)
    {
        _pipeline = pipeline;
        _store = store;
        _embedder = embedder;
        _config = config;
        _logger = logger;
        _env = env;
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
            stats.DocumentsRootPath = ResolvePath(_config.DocumentsRootPath);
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
            stats.DocumentsRootPath = ResolvePath(_config.DocumentsRootPath);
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

            // Search with threshold filtering
            var results = await _store.SearchAsync(queryVector, request.TopK ?? _config.TopK, _config.MinSimilarityThreshold, cancellationToken);

            sw.Stop();

            var hits = results.Select(r => new RagSearchHit
            {
                SourceId = r.chunk.SourceId,
                ChunkIndex = r.chunk.ChunkIndex,
                Text = r.chunk.Text.Length > 500 ? r.chunk.Text[..500] + "..." : r.chunk.Text,
                Score = r.score,
                DownloadUrl = Url.Action("Download", "Rag", new { sourceId = r.chunk.SourceId }, Request.Scheme)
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

    [HttpGet("Download/{sourceId}")]
    public async Task<IActionResult> Download(string sourceId, CancellationToken cancellationToken)
    {
        try
        {
            // URL decode the sourceId in case it contains special characters
            sourceId = Uri.UnescapeDataString(sourceId);

            // Try multiple paths to find the file
            var possiblePaths = new List<string>();

            // 1. Try the documents root path with sourceId
            var root = ResolvePath(_config.DocumentsRootPath);
            possiblePaths.Add(Path.Combine(root, sourceId));

            // 2. Get the document info from store and try its SourcePath
            var docs = await _store.GetDocumentsAsync(cancellationToken);
            var doc = docs.FirstOrDefault(d => d.SourceId == sourceId);
            if (doc != null)
            {
                possiblePaths.Add(doc.SourcePath);
                // Also try resolving the SourcePath if it's relative
                if (!Path.IsPathRooted(doc.SourcePath))
                {
                    possiblePaths.Add(Path.Combine(root, doc.SourcePath));
                }
            }

            // Find the first path that exists
            string? filePath = possiblePaths.FirstOrDefault(System.IO.File.Exists);

            if (filePath == null)
            {
                _logger.LogWarning("Download: File not found. Tried paths: {Paths}", string.Join(", ", possiblePaths));
                return NotFound(new { error = $"File not found for '{sourceId}'", triedPaths = possiblePaths });
            }

            var contentType = GetContentType(filePath);
            var fileName = Path.GetFileName(filePath);
            var fileBytes = await System.IO.File.ReadAllBytesAsync(filePath, cancellationToken);

            return File(fileBytes, contentType, fileName);
        }
        catch (Exception ex)
        {
            _logger.LogError(ex, "Download failed for {SourceId}", sourceId);
            return StatusCode(500, new { error = ex.Message });
        }
    }

    private static string GetContentType(string filePath)
    {
        var ext = Path.GetExtension(filePath).ToLowerInvariant();
        return ext switch
        {
            ".pdf" => "application/pdf",
            ".doc" => "application/msword",
            ".docx" => "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
            ".txt" => "text/plain",
            ".md" => "text/markdown",
            ".json" => "application/json",
            ".xml" => "application/xml",
            ".html" => "text/html",
            ".htm" => "text/html",
            ".csv" => "text/csv",
            _ => "application/octet-stream"
        };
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
}

public class TestSearchRequest
{
    public string Query { get; set; } = string.Empty;
    public int? TopK { get; set; }
}
