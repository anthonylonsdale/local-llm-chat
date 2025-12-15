using LLama;
using LLama.Common;
using LLama.Native;
using LLama.Sampling;
using Microsoft.Extensions.Options;
using LocalLLMChat.Models;
using System.Runtime.CompilerServices;

namespace LocalLLMChat.Services;

public class LlamaSharpService : ILlmService, IDisposable
{
    private readonly LlmSettings _settings;
    private readonly ILogger<LlamaSharpService> _logger;
    private readonly IDiagnosticsService _diagnostics;
    private LLamaWeights? _model;
    private LLamaContext? _context;
    private readonly SemaphoreSlim _loadLock = new(1, 1);
    private readonly SemaphoreSlim _inferenceLock = new(1, 1);
    private bool _disposed;

    // Runtime overridable settings
    private RuntimeLlmSettings _runtimeSettings;

    public bool IsModelLoaded => _model != null && _context != null;

    public LlmSettings Settings => _settings;
    public RuntimeLlmSettings RuntimeSettings => _runtimeSettings;

    public LlamaSharpService(
        IOptions<LlmSettings> settings,
        ILogger<LlamaSharpService> logger,
        IDiagnosticsService diagnostics)
    {
        _settings = settings.Value;
        _logger = logger;
        _diagnostics = diagnostics;
        _runtimeSettings = CreateRuntimeSettingsFromConfig();
    }

    private RuntimeLlmSettings CreateRuntimeSettingsFromConfig()
    {
        return new RuntimeLlmSettings
        {
            MaxTokens = _settings.MaxTokens,
            Temperature = _settings.Temperature,
            TopP = _settings.TopP,
            TopK = _settings.TopK,
            MinP = _settings.MinP,
            RepeatPenalty = _settings.RepeatPenalty,
            RepeatLastN = _settings.RepeatLastN,
            FrequencyPenalty = _settings.FrequencyPenalty,
            PresencePenalty = _settings.PresencePenalty,
            Seed = _settings.Seed,
            SystemPrompt = _settings.SystemPrompt,
            StopSequences = new List<string>(_settings.StopSequences)
        };
    }

    public void UpdateRuntimeSettings(RuntimeLlmSettings newSettings)
    {
        _runtimeSettings = newSettings;
        _logger.LogInformation("Runtime settings updated: Temp={Temp}, TopP={TopP}, TopK={TopK}, MaxTokens={MaxTokens}",
            newSettings.Temperature, newSettings.TopP, newSettings.TopK, newSettings.MaxTokens);
    }

    public async Task LoadModelAsync()
    {
        if (IsModelLoaded) return;

        await _loadLock.WaitAsync();
        try
        {
            if (IsModelLoaded) return;

            _logger.LogInformation("Loading model from {ModelPath}", _settings.ModelPath);

            if (!File.Exists(_settings.ModelPath))
            {
                throw new FileNotFoundException($"Model file not found at: {_settings.ModelPath}");
            }

            // Check for unsupported quantization formats
            var fileName = Path.GetFileName(_settings.ModelPath).ToUpperInvariant();
            if (fileName.Contains("MXFP") || fileName.Contains("MX4"))
            {
                throw new NotSupportedException(
                    "MXFP4/MX4 quantization format is not supported by LlamaSharp. " +
                    "Please use a different quantization like Q4_K_M, Q5_K_M, Q8_0, or F16.");
            }

            var modelParams = new ModelParams(_settings.ModelPath)
            {
                ContextSize = _settings.ContextSize,
                GpuLayerCount = _settings.GpuLayerCount,
                BatchSize = _settings.BatchSize,
                Threads = _settings.ThreadCount > 0 ? _settings.ThreadCount : null,
                FlashAttention = _settings.UseFlashAttention
            };

            _logger.LogInformation("Model params: ContextSize={ContextSize}, GpuLayers={GpuLayers}, BatchSize={BatchSize}, Threads={Threads}, FlashAttn={FlashAttn}",
                _settings.ContextSize, _settings.GpuLayerCount, _settings.BatchSize,
                _settings.ThreadCount > 0 ? _settings.ThreadCount : "auto", _settings.UseFlashAttention);

            try
            {
                _model = await LLamaWeights.LoadFromFileAsync(modelParams);
                _context = _model.CreateContext(modelParams);

                // Update memory diagnostics
                var modelSize = new FileInfo(_settings.ModelPath).Length;
                var contextMemory = EstimateContextMemory(_settings.ContextSize);
                _diagnostics.UpdateMemoryStats(modelSize, contextMemory);

                _logger.LogInformation("Model loaded - Size: {ModelSize:F2} GB, Est. Context Memory: {ContextMem:F0} MB",
                    modelSize / (1024.0 * 1024 * 1024), contextMemory / (1024.0 * 1024));
            }
            catch (Exception ex) when (ex.Message.Contains("GGML_ASSERT") || ex.Message.Contains("type"))
            {
                throw new NotSupportedException(
                    $"Failed to load model - unsupported quantization format. " +
                    $"LlamaSharp supports: Q4_0, Q4_1, Q4_K_M, Q5_0, Q5_1, Q5_K_M, Q6_K, Q8_0, F16, F32. " +
                    $"Error: {ex.Message}", ex);
            }

            _logger.LogInformation("Model loaded successfully");
        }
        finally
        {
            _loadLock.Release();
        }
    }

    private long EstimateContextMemory(uint contextSize)
    {
        // Rough estimate: each token in context needs ~2KB for KV cache (varies by model)
        return (long)contextSize * 2048;
    }

    private DefaultSamplingPipeline CreateBaseSamplingPipeline()
    {
        var pipeline = new DefaultSamplingPipeline
        {
            Temperature = _runtimeSettings.Temperature,
            TopP = _runtimeSettings.TopP,
            TopK = _runtimeSettings.TopK,
            MinP = _runtimeSettings.MinP,
            RepeatPenalty = _runtimeSettings.RepeatPenalty,
            PenaltyCount = _runtimeSettings.RepeatLastN,
            FrequencyPenalty = _runtimeSettings.FrequencyPenalty,
            PresencePenalty = _runtimeSettings.PresencePenalty
        };

        if (_runtimeSettings.Seed >= 0)
        {
            pipeline.Seed = (uint)_runtimeSettings.Seed;
        }

        return pipeline;
    }

    private DiagnosticSamplingPipeline CreateDiagnosticSamplingPipeline(Action<TokenProbabilityInfo> onTokenSampled)
    {
        var basePipeline = CreateBaseSamplingPipeline();
        return new DiagnosticSamplingPipeline(basePipeline, _diagnostics, onTokenSampled);
    }

    private InferenceParams CreateInferenceParams(ISamplingPipeline samplingPipeline)
    {
        return new InferenceParams
        {
            MaxTokens = _runtimeSettings.MaxTokens,
            SamplingPipeline = samplingPipeline,
            AntiPrompts = _runtimeSettings.StopSequences
        };
    }

    private int EstimateTokenCount(string text)
    {
        // Rough estimate: ~4 characters per token for English text
        return Math.Max(1, text.Length / 4);
    }

    public async Task<string> GenerateResponseAsync(string prompt, CancellationToken cancellationToken = default)
    {
        await LoadModelAsync();

        await _inferenceLock.WaitAsync(cancellationToken);
        try
        {
            var promptTokens = EstimateTokenCount(prompt);
            _diagnostics.StartInference(promptTokens, _runtimeSettings, _settings.ContextSize);

            var executor = new InteractiveExecutor(_context!);

            // Create diagnostic sampler that records real probabilities
            var diagnosticPipeline = CreateDiagnosticSamplingPipeline(tokenInfo =>
            {
                _diagnostics.RecordToken(
                    tokenId: tokenInfo.TokenId,
                    tokenText: tokenInfo.TokenText,
                    probability: tokenInfo.Probability,
                    topCandidates: tokenInfo.TopCandidates
                );
            });

            var inferenceParams = CreateInferenceParams(diagnosticPipeline);

            var result = new System.Text.StringBuilder();

            await foreach (var token in executor.InferAsync(prompt, inferenceParams, cancellationToken))
            {
                result.Append(token);
            }

            _diagnostics.EndInference();
            diagnosticPipeline.Dispose();

            return result.ToString().Trim();
        }
        finally
        {
            _inferenceLock.Release();
        }
    }

    public async IAsyncEnumerable<string> GenerateStreamingResponseAsync(
        string prompt,
        [EnumeratorCancellation] CancellationToken cancellationToken = default)
    {
        await LoadModelAsync();

        await _inferenceLock.WaitAsync(cancellationToken);
        DiagnosticSamplingPipeline? diagnosticPipeline = null;

        try
        {
            var promptTokens = EstimateTokenCount(prompt);
            _diagnostics.StartInference(promptTokens, _runtimeSettings, _settings.ContextSize);

            var executor = new InteractiveExecutor(_context!);

            // Create diagnostic sampler that records real probabilities
            diagnosticPipeline = CreateDiagnosticSamplingPipeline(tokenInfo =>
            {
                _diagnostics.RecordToken(
                    tokenId: tokenInfo.TokenId,
                    tokenText: tokenInfo.TokenText,
                    probability: tokenInfo.Probability,
                    topCandidates: tokenInfo.TopCandidates
                );
            });

            var inferenceParams = CreateInferenceParams(diagnosticPipeline);

            await foreach (var token in executor.InferAsync(prompt, inferenceParams, cancellationToken))
            {
                yield return token;
            }

            _diagnostics.EndInference();
        }
        finally
        {
            diagnosticPipeline?.Dispose();
            _inferenceLock.Release();
        }
    }

    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;

        _context?.Dispose();
        _model?.Dispose();
        _loadLock.Dispose();
        _inferenceLock.Dispose();
    }
}
