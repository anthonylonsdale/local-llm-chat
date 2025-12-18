namespace LocalLLMChat.Rag;

public class RagResult
{
    public string Answer { get; set; } = string.Empty;
    public List<RagSource> Sources { get; set; } = new();
    public string? DebugContextPreview { get; set; }
}

public class RagSource
{
    public string SourceId { get; set; } = string.Empty;
    public int ChunkIndex { get; set; }
    public string SourcePath { get; set; } = string.Empty;
    public float Score { get; set; }
    /// <summary>
    /// URL to download the source document
    /// </summary>
    public string? DownloadUrl { get; set; }
    /// <summary>
    /// Cosine similarity as a percentage (0-100)
    /// </summary>
    public float SimilarityPercent => Score * 100f;
}
