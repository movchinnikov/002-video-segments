using HotChocolate;

var builder = WebApplication.CreateBuilder(args);
builder.Services.AddHttpClient("videos", c => c.BaseAddress = new Uri(builder.Configuration["VideosUrl"]!));
builder.Services.AddHttpClient("embedder", c => c.BaseAddress = new Uri(builder.Configuration["EmbedderUrl"]!));
builder.Services.AddCors(o => o.AddDefaultPolicy(p => p.AllowAnyOrigin().AllowAnyHeader().AllowAnyMethod()));
builder.Services.AddSingleton(new SegmentRule(builder.Configuration.GetValue("SegmentThreshold", 0.25)));
builder.Services.AddGraphQLServer().AddQueryType<Query>().AddMutationType<Mutation>();

var app = builder.Build();
app.UseCors();
app.MapGraphQL();   // POST /graphql
app.Run();

// A video belongs to a SEGMENT (category) when its X-CLIP score reaches the threshold.
// If nothing reaches it, the best category is the segment. The rule lives here, not in the database.
public record SegmentRule(double Threshold);

public class Query
{
    public async Task<List<VideoDto>> Videos([Service] IHttpClientFactory f, [Service] SegmentRule rule, CancellationToken ct)
    {
        var videos = await f.CreateClient("videos").GetFromJsonAsync<List<VideoRaw>>("/videos", ct) ?? [];
        var cats = await CategoriesBatch(f, videos.Select(v => v.Id), ct);
        return videos.Select(v => ToDto(v, cats.GetValueOrDefault(v.Id) ?? [], [], [], [], rule)).ToList();
    }

    public async Task<VideoDto?> Video(Guid id, [Service] IHttpClientFactory f, [Service] SegmentRule rule, CancellationToken ct)
    {
        var res = await f.CreateClient("videos").GetAsync($"/videos/{id}", ct);
        if (res.StatusCode == System.Net.HttpStatusCode.NotFound) return null;
        res.EnsureSuccessStatusCode();
        var video = (await res.Content.ReadFromJsonAsync<VideoRaw>(ct))!;

        // glue: categories + related come from the embedder, titles of the related videos from the videos service
        var embedder = f.CreateClient("embedder");
        var catsTask = embedder.GetFromJsonAsync<List<ScoreRaw>>($"/videos/{id}/categories", ct);
        var captionsTask = embedder.GetFromJsonAsync<List<CaptionRaw>>($"/videos/{id}/captions", ct);
        var audioTask = embedder.GetFromJsonAsync<List<AudioRaw>>($"/videos/{id}/audio", ct);
        var relatedTask = embedder.GetFromJsonAsync<List<RelatedRaw>>($"/videos/{id}/related?limit=4", ct);
        await Task.WhenAll(catsTask, captionsTask, audioTask, relatedTask);
        var related = relatedTask.Result ?? [];
        var titles = new Dictionary<Guid, string>();
        if (related.Count > 0)
        {
            var batch = await f.CreateClient("videos").PostAsJsonAsync("/videos/batch", new { ids = related.Select(r => r.Id) }, ct);
            titles = (await batch.Content.ReadFromJsonAsync<List<VideoRaw>>(ct) ?? []).ToDictionary(v => v.Id, v => v.Title);
        }
        return ToDto(video, catsTask.Result ?? [], captionsTask.Result ?? [], audioTask.Result ?? [],
            related.Where(r => titles.ContainsKey(r.Id)).Select(r => new Related(r.Id, titles[r.Id], r.Similarity)).ToList(), rule);
    }

    static async Task<Dictionary<Guid, List<ScoreRaw>>> CategoriesBatch(IHttpClientFactory f, IEnumerable<Guid> ids, CancellationToken ct)
    {
        var list = ids.ToList();
        if (list.Count == 0) return [];
        var res = await f.CreateClient("embedder").PostAsJsonAsync("/categories/batch", new { ids = list }, ct);
        res.EnsureSuccessStatusCode();
        return await res.Content.ReadFromJsonAsync<Dictionary<Guid, List<ScoreRaw>>>(ct) ?? [];
    }

    static VideoDto ToDto(VideoRaw v, List<ScoreRaw> cats, List<CaptionRaw> captions, List<AudioRaw> audio, List<Related> related, SegmentRule rule)
    {
        var scores = cats.OrderByDescending(c => c.Score).Select(c => new CategoryScore(c.Category, c.Score)).ToList();
        var segments = scores.Where(c => c.Score >= rule.Threshold).ToList();
        if (segments.Count == 0 && scores.Count > 0) segments = [scores[0]];
        return new VideoDto(v.Id, v.Title, v.Status, v.Error, v.DurationSec, v.Width, v.Height, v.CreatedAt,
            v.HlsReady, v.DashReady, v.Analyzed, v.HlsUrl, v.DashUrl,
            v.Renditions.Select(r => new Rendition(r.Name, r.Width, r.Height, r.Bandwidth)).ToList(), scores, segments, captions.Select(c => new Caption(c.Prompt, c.Category, c.Score)).ToList(), audio.Select(a => new AudioTag(a.Label, a.Score)).ToList(), related);
    }
}

public class Mutation
{
    public async Task<bool> Reprocess(Guid id, [Service] IHttpClientFactory f, CancellationToken ct)
    {
        var res = await f.CreateClient("videos").PostAsync($"/videos/{id}/reprocess", null, ct);
        return res.IsSuccessStatusCode;
    }
}

// ---- GraphQL types --------------------------------------------------------------------------------------------
public record Rendition(string Name, int Width, int Height, int Bandwidth);
public record CategoryScore(string Category, double Score);
public record Caption(string Prompt, string Category, double Score);
public record AudioTag(string Label, double Score);
public record Related(Guid Id, string Title, double Similarity);
public record VideoDto(Guid Id, string Title, string Status, string? Error, double? DurationSec, int? Width, int? Height, DateTime CreatedAt,
    bool HlsReady, bool DashReady, bool Analyzed, string? HlsUrl, string? DashUrl,
    List<Rendition> Renditions, List<CategoryScore> Categories, List<CategoryScore> Segments, List<Caption> Captions, List<AudioTag> AudioTags, List<Related> Related);

// ---- wire formats of the other services -------------------------------------------------------------------------
record RenditionRaw(string Name, int Width, int Height, int Bandwidth);
record VideoRaw(Guid Id, string Title, string Status, string? Error, double? DurationSec, int? Width, int? Height, DateTime CreatedAt,
    bool HlsReady, bool DashReady, bool Analyzed, string? HlsUrl, string? DashUrl, List<RenditionRaw> Renditions);
record ScoreRaw(string Category, double Score);
record CaptionRaw(string Prompt, string Category, double Score);
record AudioRaw(string Label, double Score);
record RelatedRaw(Guid Id, double Similarity);

