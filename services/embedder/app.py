"""Embedder: X-CLIP (microsoft/xclip-base-patch32, pretrained, NOT fine-tuned) as a service.

POST /analyze  {videoId, bucket, key}  -> downloads the video from MinIO, samples 8 frames,
               stores a 512-d video embedding (pgvector) and the zero-shot category scores.
"""
import os
import tempfile
import threading
import time
from contextlib import asynccontextmanager

import boto3
import cv2
import numpy as np
import psycopg
import torch
from botocore.config import Config
from fastapi import FastAPI, HTTPException, Response
from pgvector.psycopg import register_vector
from pydantic import BaseModel
from transformers import XCLIPModel, XCLIPProcessor

MODEL_NAME = "microsoft/xclip-base-patch32"
NUM_FRAMES = 8
DATABASE_URL = os.environ["DATABASE_URL"]

# A category is a set of natural-language prompts. Prompts are scored against the video by X-CLIP.
CATEGORIES = {
    "sport": ["a footballer dribbling past defenders on a stadium pitch", "a basketball player dunking the ball during a game", "a tennis player serving on a court", "an athlete sprinting on a track during a race", "a swimmer racing in a pool", "a boxer fighting in a ring with punches", "martial arts fighters sparring in a MMA cage", "a person lifting heavy barbells in a gym", "a runner jogging in a city marathon", "a cyclist riding in a road race peloton", "a volleyball team spiking the ball over the net", "a hockey player skating with a puck on ice", "a golfer swinging a club on a green course", "a gymnast performing on a balance beam or rings", "a yoga or fitness class doing stretching exercises"],
    "extreme sport": ["a skier jumping off a cliff in deep powder snow", "a snowboarder doing flips in a snow park", "a skydiver in freefall with a parachute opening", "a wingsuit flyer gliding along a mountain ridge", "a climber free soloing a vertical rock wall", "a surfer riding a huge wave in the ocean", "a skateboarder doing tricks down stairs and rails", "a BMX rider doing a backflip over a ramp", "a mountain biker racing down a steep rocky trail", "a base jumper leaping off a cliff or a skyscraper", "a kayaker running white water rapids", "a motocross rider jumping dirt hills", "a bungee jumper falling from a bridge", "a parkour runner leaping between rooftops", "a GoPro first-person view of a dangerous stunt"],
    "fashion": ["a model walking down a runway in a designer dress", "a girl showing several outfits in front of a mirror", "a stylist putting together a trendy outfit with accessories", "a street style look with sneakers and a jacket", "a close-up of a fashion photoshoot with a model posing", "a haul video of clothes and shoes from a shopping trip"],
    "lifestyle": ["a person making coffee and getting ready in a cozy morning routine", "a vlogger tidying a bright apartment and watering plants", "a couple relaxing on a sofa at home with a blanket", "a day in the life of a person working and walking a dog", "a girl doing skincare and makeup in the bathroom", "a family having a weekend at home with kids"],
    "tech": ["a close-up of a new smartphone being unboxed and reviewed", "a person assembling a computer with a graphics card and circuit boards", "a humanoid robot walking and moving its arms", "a programmer typing code on a laptop with a dark screen", "a drone, VR headset or electric car being demonstrated", "a laptop and gadgets laid out on a desk in a review"],
    "travel": ["a drone shot over mountains, a lake and a winding road on a trip", "a tourist walking through narrow streets of an old European city", "a traveler on a tropical beach with palm trees and turquoise water", "a view from a plane window and an airport with suitcases", "a hiker with a backpack on a mountain trail at sunrise", "a street market and landmarks in an exotic foreign city", "beautiful nature scenery with green hills, trees and fields", "a sea or ocean coast with waves and a sunset sky", "a forest, a waterfall or a river in the wilderness", "snowy mountains and a lake in a scenic landscape", "scenic footage of a place with a text title overlay in the middle of the frame", "a calm shot of nature with no people, just landscape"],
    "food": ["a chef frying vegetables in a pan with flames in a restaurant kitchen", "hands kneading dough and baking bread in the oven", "a close-up of a plated dish being served with sauce", "a person eating a burger or noodles in a mukbang", "a barista pouring latte art", "a home cook slicing ingredients and following a recipe"],
    "music": ["a guitarist playing an acoustic guitar and singing", "a crowd cheering at a live concert with stage lights", "a pianist playing a grand piano on a stage", "a drummer playing a drum kit with sticks", "a DJ mixing tracks at a nightclub turntable", "a violinist or orchestra performing classical music"],
    "gaming": ["a first-person shooter game footage on a computer screen", "a streamer in a headset playing a video game with a controller", "an esports team playing on stage in front of an audience", "a gameplay of an open world role-playing game with a character", "a retro arcade or console game being played", "a Minecraft world with blocks being built"],
    "dance": ["a dancer performing a hip-hop routine in a studio", "a couple dancing salsa or ballroom dance with synchronized steps", "a group of girls doing a choreographed dance in front of a camera", "a ballet dancer performing on stage in a tutu", "a dance battle in the street with breakdancers", "a person dancing to a trending TikTok challenge", "a girl dancing at home in the kitchen", "a woman dancing in an ordinary room, moving around and changing her moves", "a person freestyle dancing alone in a living room in front of a phone camera", "a girl dancing energetically with arms and hips moving to music", "a person dancing a funny viral dance at home", "a woman dancing in casual clothes with different dance moves in several places"],
    "expert blog": ["a man sitting at a desk talking to the camera and explaining a topic as an expert", "a person presenting charts and slides while giving professional advice", "a talking head with a microphone sharing analysis and tips in a home office", "a doctor or lawyer explaining something to the camera", "a teacher at a whiteboard giving a lecture", "an interview with an expert in a podcast studio"],
    "board games": ["friends sitting around a table playing a board game with cards and dice", "hands moving pieces on a chess board", "a close-up of a tabletop game with miniatures, tokens and a map", "a person rolling dice and moving a token in a board game", "players holding cards in a card game like poker or Uno", "unboxing a board game and laying out its components"],
    "music videos": ["a singer lip-syncing in a stylized cinematic music video with dramatic lighting", "a pop artist performing with backup dancers and quick camera cuts in a colorful set", "a rapper performing on a city street with slow motion shots and visual effects", "a band performing in an abandoned warehouse with moody lighting and smoke", "a singer in a surreal set with neon lights and costume changes", "a cinematic story scene intercut with a singer performing"],
}
PROMPTS = [(cat, p) for cat, prompts in CATEGORIES.items() for p in prompts]

state: dict = {}
infer_lock = threading.Lock()
s3 = boto3.client(
    "s3",
    endpoint_url=os.environ["S3_ENDPOINT"],
    aws_access_key_id=os.environ["S3_ACCESS_KEY"],
    aws_secret_access_key=os.environ["S3_SECRET_KEY"],
    region_name="us-east-1",
    config=Config(s3={"addressing_style": "path"}),
)


@asynccontextmanager
async def lifespan(_: FastAPI):
    state["processor"] = XCLIPProcessor.from_pretrained(MODEL_NAME)
    state["model"] = XCLIPModel.from_pretrained(MODEL_NAME).eval()
    with db() as conn:
        conn.execute("""CREATE TABLE IF NOT EXISTS video_captions (
    video_id uuid NOT NULL REFERENCES videos(id) ON DELETE CASCADE,
    rank     int  NOT NULL,
    prompt   text NOT NULL,
    category text NOT NULL,
    score    real NOT NULL,
    PRIMARY KEY (video_id, rank)
);""")
    yield


app = FastAPI(lifespan=lifespan)


def db() -> psycopg.Connection:
    conn = psycopg.connect(DATABASE_URL, autocommit=True)
    register_vector(conn)
    return conn


def shrink(frame: np.ndarray) -> np.ndarray:
    h, w = frame.shape[:2]
    scale = 224 / min(h, w)
    return cv2.resize(frame, (int(w * scale), int(h * scale))) if scale < 1 else frame


def sample_frames(path: str, n: int = NUM_FRAMES) -> list[np.ndarray]:
    """n frames spread evenly over the whole video, RGB."""
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise ValueError("OpenCV cannot open this video")
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    frames: list[np.ndarray] = []
    if total >= n:  # seek by index
        for i in np.linspace(0, total - 1, n).astype(int):
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(i))
            ok, frame = cap.read()
            if ok:
                frames.append(frame)
    if len(frames) < n:  # webm / ogv often report no frame count: read sequentially
        cap.release()
        cap = cv2.VideoCapture(path)
        everything: list[np.ndarray] = []
        while len(everything) < 4000:
            ok, frame = cap.read()
            if not ok:
                break
            everything.append(shrink(frame))
        if not everything:
            raise ValueError("the video has no readable frames")
        frames = [everything[i] for i in np.linspace(0, len(everything) - 1, n).astype(int)]
    cap.release()
    return [cv2.cvtColor(f, cv2.COLOR_BGR2RGB) for f in frames]


class AnalyzeRequest(BaseModel):
    videoId: str
    bucket: str
    key: str


class BatchRequest(BaseModel):
    ids: list[str]


@app.get("/health")
def health(response: Response):
    if "model" not in state:
        response.status_code = 503
        return {"status": "loading"}
    return {"status": "ok", "model": MODEL_NAME}


@app.post("/analyze")
def analyze(req: AnalyzeRequest):
    started = time.time()
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "video" + os.path.splitext(req.key)[1])
        s3.download_file(req.bucket, req.key, path)
        try:
            frames = sample_frames(path)
        except ValueError as e:
            raise HTTPException(status_code=422, detail=str(e))

    processor, model = state["processor"], state["model"]
    # tokenizer and image processor are called directly: XCLIPProcessor(videos=...) silently drops the frames in recent transformers versions
    text = processor.tokenizer([p for _, p in PROMPTS], padding=True, return_tensors="pt")
    pixel_values = processor.image_processor(list(frames), return_tensors="pt")["pixel_values"]   # (1, 8, 3, 224, 224)
    with infer_lock, torch.no_grad():
        out = model(input_ids=text["input_ids"], attention_mask=text["attention_mask"], pixel_values=pixel_values)

    # mean of the 3 best prompt logits of a category (so one precise match is not diluted by unrelated prompts), then softmax across categories: a distribution that sums to 1
    logits = out.logits_per_video[0]
    cats = list(CATEGORIES)
    per_cat = torch.stack([logits[[i for i, (c, _) in enumerate(PROMPTS) if c == cat]].topk(3).values.mean() for cat in cats])
    scores = torch.softmax(per_cat, dim=0).tolist()

    # "description": X-CLIP cannot generate text, so we report the prompts closest to the video (softmax over ALL prompts)
    prompt_scores = torch.softmax(logits, dim=0)
    top = torch.topk(prompt_scores, k=min(5, len(PROMPTS)))
    captions = [{"prompt": PROMPTS[i][1], "category": PROMPTS[i][0], "score": round(float(s), 4)} for s, i in zip(top.values.tolist(), top.indices.tolist())]

    embedding = out.video_embeds[0].numpy().astype(np.float32)
    embedding = embedding / np.linalg.norm(embedding)

    with db() as conn:
        conn.execute(
            "INSERT INTO video_embeddings (video_id, model, embedding) VALUES (%s, %s, %s) "
            "ON CONFLICT (video_id) DO UPDATE SET model = EXCLUDED.model, embedding = EXCLUDED.embedding, created_at = now()",
            (req.videoId, MODEL_NAME, embedding))
        conn.execute("DELETE FROM video_categories WHERE video_id = %s", (req.videoId,))
        for cat, score in zip(cats, scores):
            conn.execute("INSERT INTO video_categories (video_id, category, score) VALUES (%s, %s, %s)", (req.videoId, cat, score))

        conn.execute("DELETE FROM video_captions WHERE video_id = %s", (req.videoId,))
        for rank, c in enumerate(captions):
            conn.execute("INSERT INTO video_captions (video_id, rank, prompt, category, score) VALUES (%s, %s, %s, %s, %s)",
                         (req.videoId, rank, c["prompt"], c["category"], c["score"]))

    return {
        "videoId": req.videoId,
        "captions": captions,
        "model": MODEL_NAME,
        "seconds": round(time.time() - started, 2),
        "categories": sorted(({"category": c, "score": round(s, 4)} for c, s in zip(cats, scores)), key=lambda x: -x["score"]),
    }


def categories_of(conn: psycopg.Connection, ids: list[str]) -> dict[str, list[dict]]:
    rows = conn.execute(
        "SELECT video_id::text, category, score FROM video_categories WHERE video_id = ANY(%s::uuid[]) ORDER BY score DESC", (ids,)
    ).fetchall()
    result: dict[str, list[dict]] = {i: [] for i in ids}
    for vid, cat, score in rows:
        result[vid].append({"category": cat, "score": round(float(score), 4)})
    return result


@app.get("/videos/{video_id}/captions")
def get_captions(video_id: str):
    with db() as conn:
        rows = conn.execute("SELECT prompt, category, score FROM video_captions WHERE video_id = %s ORDER BY rank", (video_id,)).fetchall()
    return [{"prompt": p, "category": c, "score": round(float(s), 4)} for p, c, s in rows]


@app.get("/videos/{video_id}/categories")
def get_categories(video_id: str):
    with db() as conn:
        return categories_of(conn, [video_id])[video_id]


@app.post("/categories/batch")
def categories_batch(req: BatchRequest):
    with db() as conn:
        return categories_of(conn, req.ids)


@app.get("/videos/{video_id}/related")
def related(video_id: str, limit: int = 4):
    """Nearest videos by cosine similarity of the X-CLIP embeddings (pgvector)."""
    with db() as conn:
        rows = conn.execute(
            "SELECT e.video_id::text, 1 - (e.embedding <=> t.embedding) AS similarity "
            "FROM video_embeddings e, (SELECT embedding FROM video_embeddings WHERE video_id = %s) t "
            "WHERE e.video_id <> %s ORDER BY e.embedding <=> t.embedding LIMIT %s",
            (video_id, video_id, max(1, min(limit, 20)))).fetchall()
    return [{"id": r[0], "similarity": round(float(r[1]), 4)} for r in rows]

