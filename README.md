# Lesson 02 - Where do videos come from, and how do they get a segment?

A video is uploaded, stored in MinIO, packaged for adaptive streaming (HLS and DASH, several bitrates), and
understood by a **pretrained X-CLIP model** (`microsoft/xclip-base-patch32`, no fine-tuning). The model
returns an embedding and a score for every category. A category with a high enough score is the video's **segment**.

```
React (3000) ──GraphQL──► gateway (8100) ──► videos (8101) ──► MinIO  sources/<id>/source.mp4
      │                       │                  │   ffmpeg        streams/<id>/hls/master.m3u8   (360p, 480p, 720p)
      │ upload (multipart)    │                  │                 streams/<id>/dash/manifest.mpd
      └───────────────────────┼──────────────────┘
                              └────────────► embedder (8102): X-CLIP ──► Postgres + pgvector
                                              (embedding vector(512), category scores)
```

## Services
| Service | Port | What it does |
|---|---|---|
| `web` | 3000 | React + Vite: upload, library, video page (player, segments, scores, ladder, similar videos) |
| `gateway` | 8100 | .NET 10 + HotChocolate. `POST /graphql`: `videos`, `video(id)`, `reprocess(id)`. Glues videos + categories + related |
| `videos` | 8101 | .NET 10 + Dapper. `POST /videos` (multipart), `GET /videos`, `GET /videos/{id}`. Background worker: ffmpeg → HLS + DASH → MinIO, then calls the embedder |
| `embedder` | 8102 | Python + FastAPI + X-CLIP (video) + CLAP (audio). `POST /analyze`, `GET /videos/{id}/audio`, `GET /videos/{id}/categories`, `GET /videos/{id}/related` |
| `minio` | 9000 / 9001 | S3 API / web console (`minioadmin` / `minioadmin`, demo only). Buckets: `sources` (private), `streams` (public read) |
| `postgres` | 5433 | pgvector. Tables: `videos`, `video_renditions`, `video_embeddings`, `video_categories` |

## How a category is assigned
1. 8 frames are sampled evenly over the video.
2. Every category is a set of text prompts (for example "a video of cooking food"). X-CLIP scores the frames against **all prompts**.
3. The mean of the top 3 prompt logits per category goes through a softmax: 14 scores that sum to 1. The full distribution is stored.
4. A video **belongs to a segment** when its score is at least **0.25** (`SegmentThreshold`). If no score reaches it, the best category is the segment.
5. The video embedding (512 numbers, L2-normalized) is stored in pgvector. Cosine distance gives the "similar videos".

Categories: sport, extreme sport, fashion, lifestyle, tech, travel, food, music, gaming, dance, expert blog, board games, music videos, humor sketches. The model is used as is, the weights are downloaded when the image is built.
Scores are relative to the category list: adding a category changes every score.

## Run
```bash
bash infra/up.sh          # first build downloads torch and the X-CLIP and CLAP weights: it takes a while
open http://localhost:3000
```
1. Upload any short video (a minute or less works best on a laptop CPU).
2. The video page shows the pipeline: uploaded → HLS → DASH → X-CLIP. When it is done: segments, all scores, the bitrate ladder, a player with an HLS/DASH switch and a quality menu.
3. MinIO console: http://localhost:9001 (look into `sources` and `streams`).

Without the browser:
```bash
bash scripts/upload.sh ~/Movies/clip.mp4 "My clip"      # prints the video id
curl -s localhost:8100/graphql -H 'Content-Type: application/json' \
  -d '{"query":"{ videos { id title status segments { category score } } }"}'
```
Reset everything: `docker compose -f infra/docker-compose.yml down -v`.

## Notes
- The ladder never upscales: a 480p source gets 360p and 480p only.
- HLS: each rendition is packaged with `-c copy`, the master playlist is written by the service. DASH: one ffmpeg call with all renditions.
- If the embedder fails, the streams stay available; the status is `failed` with the error text and `Reprocess` retries. When HLS and DASH are already built, `Reprocess` re-runs only X-CLIP and CLAP; the streams stay untouched.
- Credentials in compose are demo-only.

