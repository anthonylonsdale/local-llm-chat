using System.Text;

namespace LocalLLMChat.Rag;

public class PromptBuilder
{
    private readonly RagConfig _config;

    public PromptBuilder(RagConfig config)
    {
        _config = config;
    }

    public string Build(string question, IReadOnlyList<(DocumentChunk chunk, float score)> contexts)
    {
        var sb = new StringBuilder();

        // Build context section
        var contextSection = new StringBuilder();
        var total = 0;
        var maxChars = Math.Min(_config.MaxContextChars, 3000); // keep rag context compact to avoid ctx overflow
        foreach (var (chunk, score) in contexts)
        {
            var next = chunk.Text ?? string.Empty;
            var candidateLength = total + next.Length;
            if (candidateLength > maxChars) break;
            total = candidateLength;

            contextSection.AppendLine($"[Source: {chunk.SourceId} #{chunk.ChunkIndex}]");
            contextSection.AppendLine(next);
            contextSection.AppendLine();
        }

        // Use Llama-2-Chat format
        sb.AppendLine("[INST] <<SYS>>");
        sb.AppendLine("You are a helpful assistant. Answer questions using ONLY the provided context. If the context doesn't contain enough information, say you don't know. Be concise and factual. If you used context, cite the source.");
        sb.AppendLine("<</SYS>>");
        sb.AppendLine();

        if (total > 0)
        {
            sb.AppendLine("Context:");
            sb.Append(contextSection);
        }
        else
        {
            sb.AppendLine("No relevant context found in the documents.");
            sb.AppendLine();
        }

        sb.AppendLine($"Question: {question} [/INST]");

        return sb.ToString();
    }
}
