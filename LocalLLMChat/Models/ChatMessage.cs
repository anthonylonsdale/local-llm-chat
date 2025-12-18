namespace LocalLLMChat.Models;

public class ChatMessage
{
    public string Role { get; set; } = "user";
    public string Content { get; set; } = string.Empty;
    public DateTime Timestamp { get; set; } = DateTime.UtcNow;
}

public class ChatRequest
{
    public string Message { get; set; } = string.Empty;
    public string? SessionId { get; set; }
    public bool UseRag { get; set; }
}

public class ChatResponse
{
    public string Response { get; set; } = string.Empty;
    public string SessionId { get; set; } = string.Empty;
    public bool Success { get; set; }
    public string? Error { get; set; }
    /// <summary>
    /// RAG sources that were used to generate the response (when UseRag is true)
    /// </summary>
    public List<ChatRagSource>? Sources { get; set; }
}

public class ChatRagSource
{
    public string SourceId { get; set; } = string.Empty;
    public int ChunkIndex { get; set; }
    public float Score { get; set; }
    public float SimilarityPercent => Score * 100f;
    public string? DownloadUrl { get; set; }
}

public class ChatSession
{
    public string SessionId { get; set; } = Guid.NewGuid().ToString();
    public List<ChatMessage> Messages { get; set; } = new();
    public DateTime Created { get; set; } = DateTime.UtcNow;
    public DateTime LastActivity { get; set; } = DateTime.UtcNow;
}
