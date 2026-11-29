using LLMAbstraction.Core.Models;
using Xunit;

namespace LLMAbstraction.Tests.Live;

public partial class LiveProviderTests
{
    private sealed class LunaMediaProbeAttribute : TheoryAttribute
    {
        public LunaMediaProbeAttribute()
        {
            if (Environment.GetEnvironmentVariable("AGENTFLOW_LIVE") != "1" ||
                Environment.GetEnvironmentVariable("AGENTFLOW_LUNA_MEDIA_PROBE") != "1")
                Skip = "Enable live tests and set AGENTFLOW_LUNA_MEDIA_PROBE=1 for this temporary probe.";
        }
    }

    [LunaMediaProbe]
    [InlineData("beeps.wav", "3")]
    public async Task Temporary_luna_audio_bytes_in_message(string file, string expected)
    {
        var request = Request(Surface.OpenAI,
            "How many beeps are in this base64-encoded WAV? Reply with just the digit.\n" + Fixture(file));
        request.Model = "gpt-6-luna";
        request.Parameters.MaxOutputTokens = 16;

        var response = await Service(Surface.OpenAI).GenerateAsync(request);
        Assert.Equal(expected, Text(Assert.Single(response.Choices).Message));
    }

    [LunaMediaProbe]
    [InlineData("beeps.wav", "", "How many beeps are in this audio? Reply with just the digit.", "3")]
    [InlineData("swatch.avi", "video/avi", "What is the dominant color in this video? Reply with just the color.", "blue")]
    public async Task Temporary_luna_media_input(string file, string mime, string question, string expected)
    {
        var request = Request(Surface.OpenAI, question);
        request.Model = "gpt-6-luna";
        request.Parameters.MaxOutputTokens = 16;
        request.Messages[0].Content.Add(new MediaContent
        {
            MediaType = mime,
            Source = new() { FileName = file, Base64Data = Fixture(file) }
        });

        var response = await Service(Surface.OpenAI).GenerateAsync(request);
        var answer = Text(Assert.Single(response.Choices).Message).TrimEnd('.');
        Assert.Equal(expected, answer, ignoreCase: true);
    }
}
