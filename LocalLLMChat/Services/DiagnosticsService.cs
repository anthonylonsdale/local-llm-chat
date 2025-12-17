using LocalLLMChat.Models;
using System.Collections.Concurrent;

namespace LocalLLMChat.Services;

public interface IDiagnosticsService
{
    InferenceDiagnostics CurrentDiagnostics { get; }
    event EventHandler<InferenceDiagnostics>? DiagnosticsUpdated;

    void StartInference(int promptTokens, RuntimeLlmSettings settings, uint contextSize);
    void RecordToken(int tokenId, string tokenText, float probability, List<TokenCandidate>? topCandidates = null);
    void EndInference();
    void UpdateMemoryStats(long modelMemory, long contextMemory);
    void Reset();

    /// <summary>
    /// Get current visualization data packet with real metrics
    /// </summary>
    VisualizationDataPacket GetVisualizationPacket();
}

public class DiagnosticsService : IDiagnosticsService
{
    private readonly ILogger<DiagnosticsService> _logger;
    private InferenceDiagnostics _current = new();
    private DateTime _lastTokenTime;
    private readonly object _lock = new();
    private const int MaxRecentTokens = 50;
    private const int MaxHistorySize = 20;

    // Running statistics for normalization
    private readonly Queue<double> _speedHistory = new();
    private double _runningAvgSpeed = 7.0; // Initial estimate

    public InferenceDiagnostics CurrentDiagnostics
    {
        get
        {
            lock (_lock)
            {
                return _current;
            }
        }
    }

    public event EventHandler<InferenceDiagnostics>? DiagnosticsUpdated;

    public DiagnosticsService(ILogger<DiagnosticsService> logger)
    {
        _logger = logger;
    }

    public void StartInference(int promptTokens, RuntimeLlmSettings settings, uint contextSize)
    {
        lock (_lock)
        {
            _current = new InferenceDiagnostics
            {
                InferenceStartTime = DateTime.UtcNow,
                PromptTokenCount = promptTokens,
                ContextSize = (int)contextSize,
                Temperature = settings.Temperature,
                TopP = settings.TopP,
                TopK = settings.TopK,
                MinP = settings.MinP,
                RepeatPenalty = settings.RepeatPenalty,
                IsGenerating = true,
                Status = "Processing prompt...",
                CurrentPhase = InferencePhase.ProcessingPrompt
            };
            _lastTokenTime = _current.InferenceStartTime;

            // Initialize visualization with prompt processing state
            _current.Visualization = new VisualizationMetrics
            {
                EmbeddingLayerActivity = 0.8f,  // High during prompt processing
                AttentionLayerActivity = 0.6f,
                FeedForwardActivity = 0.5f,
                OutputLayerActivity = 0.1f,
                PromptProcessingProgress = 0f
            };
        }

        _logger.LogDebug("Inference started: {PromptTokens} prompt tokens, context size {ContextSize}",
            promptTokens, contextSize);

        NotifyUpdate();
    }

    public void RecordToken(int tokenId, string tokenText, float probability, List<TokenCandidate>? topCandidates = null)
    {
        lock (_lock)
        {
            var now = DateTime.UtcNow;
            var tokenGenTime = (now - _lastTokenTime).TotalMilliseconds;

            // First token - transition from prompt processing to generation
            if (_current.FirstTokenTime == null)
            {
                _current.FirstTokenTime = now;
                _current.TimeToFirstTokenMs = (now - _current.InferenceStartTime).TotalMilliseconds;
                _current.PromptProcessingSpeed = _current.PromptTokenCount / (_current.TimeToFirstTokenMs / 1000.0);
                _current.Status = "Generating...";
                _current.CurrentPhase = InferencePhase.Generating;
            }

            _current.LastTokenTime = now;
            _current.GeneratedTokenCount++;

            // Calculate tokens per second
            var totalGenTime = (now - (_current.FirstTokenTime ?? now)).TotalSeconds;
            if (totalGenTime > 0)
            {
                _current.TokensPerSecond = _current.GeneratedTokenCount / totalGenTime;
            }

            // Track speed history for normalization
            if (tokenGenTime > 0)
            {
                var instantSpeed = 1000.0 / tokenGenTime; // tokens per second
                _speedHistory.Enqueue(instantSpeed);
                if (_speedHistory.Count > MaxHistorySize)
                    _speedHistory.Dequeue();
                _runningAvgSpeed = _speedHistory.Average();
            }

            // Calculate entropy from probability
            var logProb = probability > 0 ? MathF.Log(probability) : -100f;
            var entropy = -probability * logProb;

            // Update context utilization
            _current.ContextUsed = _current.PromptTokenCount + _current.GeneratedTokenCount;
            _current.ContextUtilization = (_current.ContextUsed / (double)_current.ContextSize) * 100;

            // Create token info
            var tokenInfo = new TokenInfo
            {
                TokenId = tokenId,
                TokenText = tokenText,
                Probability = probability,
                LogProbability = logProb,
                Entropy = entropy,
                Timestamp = now,
                GenerationTimeMs = tokenGenTime,
                TopCandidates = topCandidates ?? new List<TokenCandidate>()
            };

            _current.RecentTokens.Add(tokenInfo);

            // Keep only recent tokens
            if (_current.RecentTokens.Count > MaxRecentTokens)
            {
                _current.RecentTokens.RemoveAt(0);
            }

            // Update average entropy
            if (_current.RecentTokens.Count > 0)
            {
                _current.AverageTokenEntropy = _current.RecentTokens.Average(t => t.Entropy);
                // Perplexity = exp(average negative log probability)
                var avgNegLogProb = _current.RecentTokens.Average(t => -t.LogProbability);
                _current.EstimatedPerplexity = Math.Exp(avgNegLogProb);
            }

            _current.TotalInferenceTimeMs = (now - _current.InferenceStartTime).TotalMilliseconds;
            _lastTokenTime = now;

            // Calculate REAL visualization metrics from actual data
            UpdateVisualizationMetrics(probability, entropy, tokenGenTime, topCandidates);
        }

        NotifyUpdate();
    }

    private void UpdateVisualizationMetrics(float probability, double entropy, double tokenGenTimeMs, List<TokenCandidate>? topCandidates)
    {
        var viz = _current.Visualization;

        // Output confidence: derived from the probability of the chosen token
        // High probability = high confidence = strong output layer signal
        viz.OutputConfidence = probability;
        viz.CurrentTokenProbability = probability;
        viz.CurrentTokenEntropy = (float)entropy;
        viz.CurrentTokenPosition = _current.GeneratedTokenCount;

        // Top token concentration: sum of top-5 probabilities
        // High concentration = focused prediction, low = uncertain
        if (topCandidates != null && topCandidates.Count > 0)
        {
            viz.TopTokenConcentration = topCandidates.Sum(c => c.Probability);
        }

        // Normalize entropy to 0-1 range (entropy typically 0-10 for LLMs)
        // Low entropy = focused attention, high entropy = spread attention
        var normalizedEntropy = (float)Math.Min(entropy / 5.0, 1.0);
        viz.AttentionSpread = normalizedEntropy;

        // Compute intensity: based on generation speed relative to average
        // Slower generation = more computation = higher intensity
        var instantSpeed = tokenGenTimeMs > 0 ? 1000.0 / tokenGenTimeMs : _runningAvgSpeed;
        var speedRatio = instantSpeed / Math.Max(_runningAvgSpeed, 0.1);
        viz.ComputeIntensity = (float)Math.Clamp(1.0 - (speedRatio - 0.5) * 0.5, 0, 1);
        viz.NormalizedGenerationSpeed = (float)Math.Clamp(speedRatio, 0, 2);

        // Distribution flatness: inverse of concentration
        viz.DistributionFlatness = 1.0f - viz.TopTokenConcentration;

        // Now derive "layer activities" from these real metrics
        // These represent what we can infer about layer behavior from output statistics

        // Embedding layer: active when processing context, indicated by token variety
        // If recent tokens have high entropy variance, embedding is "active"
        if (_current.RecentTokens.Count >= 3)
        {
            var recentEntropies = _current.RecentTokens.TakeLast(5).Select(t => t.Entropy);
            var entropyVariance = CalculateVariance(recentEntropies);
            viz.EmbeddingLayerActivity = (float)Math.Clamp(0.3 + entropyVariance * 2, 0, 1);
        }
        else
        {
            viz.EmbeddingLayerActivity = 0.5f;
        }

        // Attention layer: high when entropy is medium (considering many options)
        // Low entropy = already decided, high entropy = too uncertain
        // Peak attention activity at medium entropy
        var attentionFromEntropy = 1.0f - Math.Abs(normalizedEntropy - 0.5f) * 2;
        viz.AttentionLayerActivity = (float)Math.Clamp(attentionFromEntropy + viz.ComputeIntensity * 0.3, 0, 1);

        // Feed-forward layer: correlates with compute intensity
        // FFN does the heavy lifting, so more compute = more FFN activity
        viz.FeedForwardActivity = (float)Math.Clamp(viz.ComputeIntensity * 0.7 + 0.3, 0, 1);

        // Output layer: directly from probability/confidence
        // High confidence = strong output signal
        viz.OutputLayerActivity = (float)Math.Clamp(probability * 1.5, 0, 1);

        // Update history for sparklines
        viz.RecentProbabilities.Add(probability);
        viz.RecentEntropies.Add((float)entropy);
        if (viz.RecentProbabilities.Count > MaxHistorySize)
            viz.RecentProbabilities.RemoveAt(0);
        if (viz.RecentEntropies.Count > MaxHistorySize)
            viz.RecentEntropies.RemoveAt(0);
    }

    private static double CalculateVariance(IEnumerable<double> values)
    {
        var list = values.ToList();
        if (list.Count < 2) return 0;
        var mean = list.Average();
        return list.Sum(v => Math.Pow(v - mean, 2)) / list.Count;
    }

    public void EndInference()
    {
        lock (_lock)
        {
            _current.IsGenerating = false;
            _current.Status = "Complete";
            _current.CurrentPhase = InferencePhase.Complete;
            _current.TotalInferenceTimeMs = (DateTime.UtcNow - _current.InferenceStartTime).TotalMilliseconds;

            // Reset visualization to idle state
            _current.Visualization.EmbeddingLayerActivity = 0.05f;
            _current.Visualization.AttentionLayerActivity = 0.05f;
            _current.Visualization.FeedForwardActivity = 0.05f;
            _current.Visualization.OutputLayerActivity = 0.05f;
        }

        _logger.LogDebug("Inference complete: {GeneratedTokens} tokens in {TotalTime:F0}ms ({TokensPerSec:F1} t/s)",
            _current.GeneratedTokenCount, _current.TotalInferenceTimeMs, _current.TokensPerSecond);

        NotifyUpdate();
    }

    public void UpdateMemoryStats(long modelMemory, long contextMemory)
    {
        lock (_lock)
        {
            _current.ModelMemoryBytes = modelMemory;
            _current.ContextMemoryBytes = contextMemory;
        }

        NotifyUpdate();
    }

    public void Reset()
    {
        lock (_lock)
        {
            _current = new InferenceDiagnostics();
            _current.CurrentPhase = InferencePhase.Idle;
        }

        NotifyUpdate();
    }

    public VisualizationDataPacket GetVisualizationPacket()
    {
        lock (_lock)
        {
            var viz = _current.Visualization;
            var lastToken = _current.RecentTokens.LastOrDefault();

            return new VisualizationDataPacket
            {
                Timestamp = DateTimeOffset.UtcNow.ToUnixTimeMilliseconds(),
                Phase = _current.CurrentPhase,
                IsActive = _current.IsGenerating,

                // Real metrics
                TokensPerSecond = (float)_current.TokensPerSecond,
                GeneratedTokens = _current.GeneratedTokenCount,
                ContextUtilization = (float)_current.ContextUtilization,

                // Current token info
                CurrentToken = lastToken?.TokenText,
                CurrentProbability = lastToken?.Probability ?? 0,
                CurrentEntropy = lastToken?.Entropy != null ? (float)lastToken.Entropy : 0,
                TopCandidates = lastToken?.TopCandidates?.Take(5).Select(c => new TokenCandidateSimple
                {
                    Text = c.TokenText,
                    Probability = c.Probability
                }).ToList(),

                // Derived visualization values (from real data)
                EmbeddingActivity = viz.EmbeddingLayerActivity,
                AttentionActivity = viz.AttentionLayerActivity,
                FeedForwardActivity = viz.FeedForwardActivity,
                OutputActivity = viz.OutputLayerActivity,

                // Distribution metrics
                Confidence = viz.OutputConfidence,
                Uncertainty = viz.AttentionSpread,

                // Sparklines
                ProbabilityHistory = viz.RecentProbabilities.ToList(),
                EntropyHistory = viz.RecentEntropies.ToList(),
                SpeedHistory = _speedHistory.Select(s => (float)s).ToList()
            };
        }
    }

    private void NotifyUpdate()
    {
        try
        {
            DiagnosticsUpdated?.Invoke(this, CurrentDiagnostics);
        }
        catch (Exception ex)
        {
            _logger.LogWarning(ex, "Error notifying diagnostics update");
        }
    }
}
