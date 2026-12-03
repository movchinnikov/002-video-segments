CREATE EXTENSION IF NOT EXISTS vector;

-- ============ owned by the `videos` service ============
CREATE TABLE videos (
    id           uuid PRIMARY KEY,
    title        text        NOT NULL,
    status       text        NOT NULL DEFAULT 'uploaded',   -- uploaded -> processing -> ready | failed
    source_key   text        NOT NULL,                      -- key in the `sources` bucket
    duration_sec real,
    width        int,
    height       int,
    hls_ready    boolean     NOT NULL DEFAULT false,
    dash_ready   boolean     NOT NULL DEFAULT false,
    analyzed     boolean     NOT NULL DEFAULT false,        -- X-CLIP embedding + categories stored
    error        text,
    created_at   timestamptz NOT NULL DEFAULT now(),
    updated_at   timestamptz NOT NULL DEFAULT now()
);
CREATE INDEX ON videos (status, created_at);

-- the adaptive bitrate ladder that was actually produced
CREATE TABLE video_renditions (
    video_id  uuid NOT NULL,
    name      text NOT NULL,        -- 360p | 480p | 720p
    width     int  NOT NULL,
    height    int  NOT NULL,
    bandwidth int  NOT NULL,        -- bits per second, as written to the HLS master playlist
    PRIMARY KEY (video_id, name)
);

-- ============ owned by the `embedder` service ============
-- one L2-normalized X-CLIP video embedding per video. The model name is stored: embeddings of different models are not comparable.
CREATE TABLE video_embeddings (
    video_id   uuid PRIMARY KEY,
    model      text        NOT NULL,
    embedding  vector(512) NOT NULL,
    created_at timestamptz NOT NULL DEFAULT now()
);

-- the full zero-shot distribution (scores of all categories sum to 1). A "segment" is decided later by a threshold.
CREATE TABLE video_categories (
    video_id uuid  NOT NULL,
    category text  NOT NULL,
    score    real  NOT NULL,
    PRIMARY KEY (video_id, category)
);
CREATE INDEX ON video_categories (category, score DESC);


-- the prompts X-CLIP finds closest to the video: its "description" (X-CLIP cannot generate text)
CREATE TABLE IF NOT EXISTS video_captions (
    video_id uuid NOT NULL REFERENCES videos(id) ON DELETE CASCADE,
    rank     int  NOT NULL,
    prompt   text NOT NULL,
    category text NOT NULL,
    score    real NOT NULL,
    PRIMARY KEY (video_id, rank)
);

-- CLAP zero-shot audio tags: what the soundtrack of the video sounds like
CREATE TABLE IF NOT EXISTS video_audio_tags (
    video_id uuid NOT NULL REFERENCES videos(id) ON DELETE CASCADE,
    rank     int  NOT NULL,
    label    text NOT NULL,
    score    real NOT NULL,
    PRIMARY KEY (video_id, rank)
);
