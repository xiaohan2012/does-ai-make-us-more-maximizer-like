"""Model display names and colors shared by the plot scripts."""

import seaborn as sns

# OpenRouter model ID (without provider prefix) to display name, in plot order.
# Anthropic tiers come first, smallest to largest.
MODEL_LABELS = {
    "claude-haiku-5.5": "Haiku 5.5",
    "claude-sonnet-5.6": "Sonnet 5.6",
    "claude-opus-5.6": "Opus 5.6",
    "claude-fable-5.2": "Fable 5.2",
    "gpt-6.3-astra": "GPT-6.3 Astra",
    "gemini-4-argon": "Gemini 4 Argon",
    "deepseek-v4-pro-0813": "DeepSeek V4 Pro",
    "kimi-k3.1-pro": "Kimi K3.1 Pro",
    "qwen4-max": "Qwen4 Max",
}

# Keyed by display name so a model keeps its color when others are missing from a plot.
# Anthropic tiers in shades of blue, light to dark by size; other families in distinct hues.
MODEL_COLORS = dict(
    zip(
        MODEL_LABELS.values(),
        sns.color_palette("Blues", 6)[2:] + sns.color_palette(["#2ca02c", "#ff7f0e", "#d62728", "#e377c2", "#bcbd22"]),
    )
)
