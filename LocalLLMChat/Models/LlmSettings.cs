namespace LocalLLMChat.Models;

public class LlmSettings
{
    // Model Loading Settings
    public string ModelPath { get; set; } = string.Empty;
    public uint ContextSize { get; set; } = 2048;
    public int GpuLayerCount { get; set; } = 0;
    public uint BatchSize { get; set; } = 512;
    public int ThreadCount { get; set; } = 0; // 0 = auto-detect
    public bool UseFlashAttention { get; set; } = false;

    // Generation Settings
    public int MaxTokens { get; set; } = 512;
    public float Temperature { get; set; } = 0.7f;
    public float TopP { get; set; } = 0.9f;
    public int TopK { get; set; } = 40;
    public float MinP { get; set; } = 0.05f;
    public float RepeatPenalty { get; set; } = 1.1f;
    public int RepeatLastN { get; set; } = 64; // Tokens to consider for repeat penalty
    public float FrequencyPenalty { get; set; } = 0.0f;
    public float PresencePenalty { get; set; } = 0.0f;
    public int Seed { get; set; } = -1; // -1 = random

    // System Prompt
    public string SystemPrompt { get; set; } = "You are a helpful AI assistant. You provide clear, accurate, and concise responses to user questions.";

    // Stop Sequences
    public List<string> StopSequences { get; set; } = new() { "User:", "\nUser:", "Human:", "\nHuman:" };
}

// Runtime settings that can be changed without reloading the model
public class RuntimeLlmSettings
{
    public int MaxTokens { get; set; }
    public float Temperature { get; set; }
    public float TopP { get; set; }
    public int TopK { get; set; }
    public float MinP { get; set; }
    public float RepeatPenalty { get; set; }
    public int RepeatLastN { get; set; }
    public float FrequencyPenalty { get; set; }
    public float PresencePenalty { get; set; }
    public int Seed { get; set; }
    public string SystemPrompt { get; set; } = string.Empty;
    public List<string> StopSequences { get; set; } = new();
}
