namespace LocalLLMChat.Models;

public class InferenceDiagnostics
{
    // Timing
    public DateTime InferenceStartTime { get; set; }
    public DateTime? FirstTokenTime { get; set; }
    public DateTime? LastTokenTime { get; set; }
    public double TimeToFirstTokenMs { get; set; }
    public double TotalInferenceTimeMs { get; set; }

    // Token Stats
    public int PromptTokenCount { get; set; }
    public int GeneratedTokenCount { get; set; }
    public double TokensPerSecond { get; set; }
    public double PromptProcessingSpeed { get; set; } // tokens/sec for prompt eval

    // Context
    public int ContextSize { get; set; }
    public int ContextUsed { get; set; }
    public double ContextUtilization { get; set; } // percentage

    // Sampling Info
    public float Temperature { get; set; }
    public float TopP { get; set; }
    public int TopK { get; set; }
    public float MinP { get; set; }
    public float RepeatPenalty { get; set; }

    // Memory (estimated)
    public long ModelMemoryBytes { get; set; }
    public long ContextMemoryBytes { get; set; }
    public string ModelMemoryFormatted => FormatBytes(ModelMemoryBytes);
    public string ContextMemoryFormatted => FormatBytes(ContextMemoryBytes);

    // Token Stream (last N tokens with their info)
    public List<TokenInfo> RecentTokens { get; set; } = new();

    // Entropy/Perplexity estimates
    public double AverageTokenEntropy { get; set; }
    public double EstimatedPerplexity { get; set; }

    // Status
    public bool IsGenerating { get; set; }
    public string Status { get; set; } = "Idle";

    // Inference Phase Tracking
    public InferencePhase CurrentPhase { get; set; } = InferencePhase.Idle;
    public int CurrentLayerEstimate { get; set; } // Estimated layer being processed (0-31 for 7B model)

    // Visualization Metrics (derived from real data)
    public VisualizationMetrics Visualization { get; set; } = new();

    private static string FormatBytes(long bytes)
    {
        if (bytes < 1024) return $"{bytes} B";
        if (bytes < 1024 * 1024) return $"{bytes / 1024.0:F1} KB";
        if (bytes < 1024 * 1024 * 1024) return $"{bytes / (1024.0 * 1024):F1} MB";
        return $"{bytes / (1024.0 * 1024 * 1024):F2} GB";
    }
}

public class TokenInfo
{
    public int TokenId { get; set; }
    public string TokenText { get; set; } = string.Empty;
    public float Probability { get; set; }
    public float LogProbability { get; set; }
    public double Entropy { get; set; }
    public DateTime Timestamp { get; set; }
    public double GenerationTimeMs { get; set; }

    // Top alternatives considered
    public List<TokenCandidate> TopCandidates { get; set; } = new();
}

public class TokenCandidate
{
    public int TokenId { get; set; }
    public string TokenText { get; set; } = string.Empty;
    public float Probability { get; set; }
    public float LogProbability { get; set; }
}

public class LayerActivation
{
    public int LayerIndex { get; set; }
    public string LayerName { get; set; } = string.Empty;
    public float MeanActivation { get; set; }
    public float MaxActivation { get; set; }
    public float MinActivation { get; set; }
    public float Variance { get; set; }
    public float L2Norm { get; set; }
}

public enum InferencePhase
{
    Idle,
    LoadingModel,
    ProcessingPrompt,
    Generating,
    Sampling,
    Complete
}

/// <summary>
/// Real metrics derived from actual inference data for visualization
/// </summary>
public class VisualizationMetrics
{
    // Derived from token probability - high confidence = concentrated distribution
    public float OutputConfidence { get; set; }

    // Derived from entropy - low entropy = focused attention, high = spread
    public float AttentionSpread { get; set; }

    // Derived from token generation speed vs average
    public float ComputeIntensity { get; set; }

    // Derived from probability distribution shape
    public float EmbeddingActivity { get; set; }

    // Normalized 0-1 values for each "layer type" in visualization
    public float EmbeddingLayerActivity { get; set; }
    public float AttentionLayerActivity { get; set; }
    public float FeedForwardActivity { get; set; }
    public float OutputLayerActivity { get; set; }

    // Current token being processed info
    public int CurrentTokenPosition { get; set; }
    public float CurrentTokenProbability { get; set; }
    public float CurrentTokenEntropy { get; set; }

    // Distribution stats
    public float TopTokenConcentration { get; set; } // Sum of top-5 probabilities
    public float DistributionFlatness { get; set; } // How flat/peaked the distribution is

    // Timing-based metrics
    public float NormalizedGenerationSpeed { get; set; } // Relative to running average
    public float PromptProcessingProgress { get; set; } // 0-1 during prompt processing

    // Last N token probabilities for sparkline visualization
    public List<float> RecentProbabilities { get; set; } = new();
    public List<float> RecentEntropies { get; set; } = new();
}

/// <summary>
/// Real-time visualization data packet sent to frontend
/// </summary>
public class VisualizationDataPacket
{
    public long Timestamp { get; set; }
    public InferencePhase Phase { get; set; }
    public bool IsActive { get; set; }

    // Real metrics
    public float TokensPerSecond { get; set; }
    public int GeneratedTokens { get; set; }
    public float ContextUtilization { get; set; }

    // Current token info (when generating)
    public string? CurrentToken { get; set; }
    public float CurrentProbability { get; set; }
    public float CurrentEntropy { get; set; }
    public List<TokenCandidateSimple>? TopCandidates { get; set; }

    // Derived visualization values (0-1 range)
    public float EmbeddingActivity { get; set; }
    public float AttentionActivity { get; set; }
    public float FeedForwardActivity { get; set; }
    public float OutputActivity { get; set; }

    // Distribution metrics
    public float Confidence { get; set; }
    public float Uncertainty { get; set; }

    // Sparklines (last 20 values)
    public List<float>? ProbabilityHistory { get; set; }
    public List<float>? EntropyHistory { get; set; }
    public List<float>? SpeedHistory { get; set; }
}

public class TokenCandidateSimple
{
    public string Text { get; set; } = string.Empty;
    public float Probability { get; set; }
}
