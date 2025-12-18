using LLama;
using LLama.Common;

namespace LocalLLMChat.Rag;

/// <summary>
/// GGUF embedding generator using LLamaSharp 0.25.0 API.
/// </summary>
public class GgufEmbeddingGenerator : IDisposable
{
    private const int EmbeddingContextSize = 512;   // stay within trained ctx to avoid ggml asserts
    private const int EmbeddingBatchSize = 32;       // conservative batch for CPU
    private readonly RagConfig _config;
    private readonly ILogger<GgufEmbeddingGenerator> _logger;
    private readonly IHostEnvironment _env;
    private readonly SemaphoreSlim _lock = new(1, 1);

    private LLamaWeights? _weights;
    private LLamaEmbedder? _embedder;
    private bool _disposed;

    public GgufEmbeddingGenerator(RagConfig config, ILogger<GgufEmbeddingGenerator> logger, IHostEnvironment env)
    {
        _config = config;
        _logger = logger;
        _env = env;
    }

    public async Task<IReadOnlyList<float>> EmbedAsync(string text, CancellationToken cancellationToken = default)
    {
        if (string.IsNullOrWhiteSpace(text))
        {
            return Array.Empty<float>();
        }

        await _lock.WaitAsync(cancellationToken);
        try
        {
            await EnsureInitializedAsync(cancellationToken);
            var embeddings = await _embedder!.GetEmbeddings(text.Trim(), cancellationToken);
            // GetEmbeddings returns IReadOnlyList<float[]>, take first result
            return embeddings.Count > 0 ? embeddings[0] : Array.Empty<float>();
        }
        catch (Exception ex)
        {
            _logger.LogError(ex, "Embedding failed");
            return Array.Empty<float>();
        }
        finally
        {
            _lock.Release();
        }
    }

    public async Task<IReadOnlyList<IReadOnlyList<float>>> EmbedBatchAsync(IReadOnlyList<string> texts, CancellationToken cancellationToken = default)
    {
        if (texts == null || texts.Count == 0)
        {
            return Array.Empty<IReadOnlyList<float>>();
        }

        await _lock.WaitAsync(cancellationToken);
        try
        {
            await EnsureInitializedAsync(cancellationToken);
            var results = new List<IReadOnlyList<float>>(texts.Count);

            foreach (var t in texts)
            {
                cancellationToken.ThrowIfCancellationRequested();
                var text = (t ?? string.Empty).Trim();
                if (text.Length == 0)
                {
                    results.Add(Array.Empty<float>());
                    continue;
                }
                var embeddings = await _embedder!.GetEmbeddings(text, cancellationToken);
                // GetEmbeddings returns IReadOnlyList<float[]>, take first result
                results.Add(embeddings.Count > 0 ? embeddings[0] : Array.Empty<float>());
            }

            return results;
        }
        catch (Exception ex)
        {
            _logger.LogError(ex, "Embedding batch failed");
            return Array.Empty<IReadOnlyList<float>>();
        }
        finally
        {
            _lock.Release();
        }
    }

    private async Task EnsureInitializedAsync(CancellationToken cancellationToken = default)
    {
        if (_embedder != null) return;

        var modelPath = ResolvePath(_config.EmbeddingModelPath);
        if (string.IsNullOrWhiteSpace(modelPath) || !File.Exists(modelPath))
        {
            throw new FileNotFoundException($"Embedding GGUF not found at '{modelPath}'. Place the embedding model there.");
        }

        _logger.LogInformation("Loading embedding model from {ModelPath}", modelPath);

        var modelParams = new ModelParams(modelPath)
        {
            ContextSize = EmbeddingContextSize,
            BatchSize = EmbeddingBatchSize,
            UBatchSize = EmbeddingBatchSize,  // Must match BatchSize for non-causal (embedding) models
            GpuLayerCount = 0,  // CPU only for embeddings
            Embeddings = true   // Enable embedding mode
        };

        _weights = await LLamaWeights.LoadFromFileAsync(modelParams, cancellationToken);
        _embedder = new LLamaEmbedder(_weights, modelParams);

        _logger.LogInformation("Embedding model loaded successfully");
    }

    private string ResolvePath(string path)
    {
        if (string.IsNullOrEmpty(path)) return path;

        if (path.StartsWith("~"))
        {
            var root = _env.ContentRootPath.TrimEnd(Path.DirectorySeparatorChar);
            return Path.Combine(root, path.TrimStart('~', '/', '\\'));
        }
        return path;
    }

    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;

        _embedder?.Dispose();
        _weights?.Dispose();
        _lock.Dispose();
    }
}
