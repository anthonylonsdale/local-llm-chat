namespace LocalLLMChat.Rag;

public class RagStoreStats
{
    public int TotalChunks { get; set; }
    public int UniqueDocuments { get; set; }
    public long DatabaseSizeBytes { get; set; }
    public string DatabaseSize => FormatSize(DatabaseSizeBytes);
    public DateTimeOffset? LastIngestedAt { get; set; }
    public string LastIngestedDisplay => LastIngestedAt?.ToLocalTime().ToString("g") ?? "n/a";
    public string? DatabasePath { get; set; }
    public string? DocumentsRootPath { get; set; }

    private static string FormatSize(long bytes)
    {
        string[] sizes = { "B", "KB", "MB", "GB" };
        int order = 0;
        double size = bytes;
        while (size >= 1024 && order < sizes.Length - 1)
        {
            order++;
            size /= 1024;
        }
        return $"{size:0.##} {sizes[order]}";
    }
}

public class RagDocumentInfo
{
    public string SourceId { get; set; } = string.Empty;
    public string SourcePath { get; set; } = string.Empty;
    public int ChunkCount { get; set; }
    public DateTimeOffset FirstIngested { get; set; }
    public DateTimeOffset LastIngested { get; set; }
}

public class RagSearchResult
{
    public string Query { get; set; } = string.Empty;
    public List<RagSearchHit> Hits { get; set; } = new();
    public string GeneratedPrompt { get; set; } = string.Empty;
    public double SearchTimeMs { get; set; }
}

public class RagSearchHit
{
    public string SourceId { get; set; } = string.Empty;
    public int ChunkIndex { get; set; }
    public string Text { get; set; } = string.Empty;
    public float Score { get; set; }
    public string? DownloadUrl { get; set; }
    public float SimilarityPercent => Score * 100f;
}
