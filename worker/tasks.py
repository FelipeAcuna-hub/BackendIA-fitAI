import os, json, cv2, numpy as np, mediapipe as mp
import uuid

from sqlalchemy import create_engine, text

engine = create_engine(os.getenv("DATABASE_URL"), pool_pre_ping=True)
mp_pose = mp.solutions.pose

def analyze_squat(video_url: str):
    cap = cv2.VideoCapture(video_url)
    if not cap.isOpened():
        raise RuntimeError("No se pudo abrir el video")

    reps = 0
    phase = "up"
    knee_angles = []

    with mp_pose.Pose(static_image_mode=False) as pose:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            res = pose.process(rgb)
            if not res.pose_landmarks:
                continue
            lm = res.pose_landmarks.landmark
            hip, knee, ankle = lm[24], lm[26], lm[28]
            v1 = np.array([hip.x - knee.x, hip.y - knee.y])
            v2 = np.array([ankle.x - knee.x, ankle.y - knee.y])
            angle = float(np.degrees(np.arccos(
                np.clip(np.dot(v1, v2) / (np.linalg.norm(v1)*np.linalg.norm(v2) + 1e-9), -1, 1)
            )))
            knee_angles.append(angle)
            if angle < 90 and phase == "up":
                phase = "down"
            if angle > 160 and phase == "down":
                reps += 1
                phase = "up"

    cap.release()
    stats = {
        "min": float(np.min(knee_angles)) if knee_angles else None,
        "max": float(np.max(knee_angles)) if knee_angles else None,
        "mean": float(np.mean(knee_angles)) if knee_angles else None,
    }
    score = (stats["max"] - stats["min"]) / 10.0 if stats["min"] else None
    return {"reps": reps, "score": score, "details": {"knee_angle_stats": stats}}

def run_analysis(job_id: str, video_url: str, exercise: str):
    fn = {"squat": analyze_squat}.get(exercise.lower())
    if not fn:
        raise ValueError(f"Ejercicio no soportado: {exercise}")

    with engine.begin() as conn:
        conn.execute(text("UPDATE jobs SET status='running', updated_at=now() WHERE id=:id"), {"id": job_id})
    try:
        result = fn(video_url)
        with engine.begin() as conn:
            conn.execute(
                text("INSERT INTO analyses(job_id,exercise,reps,score,details) VALUES (:j,:e,:r,:s,:d)"),
                {"j": job_id, "e": exercise, "r": result["reps"], "s": result["score"], "d": json.dumps(result["details"])},
            )
            conn.execute(text("UPDATE jobs SET status='succeeded', updated_at=now() WHERE id=:id"), {"id": job_id})
    except Exception:
        with engine.begin() as conn:
            conn.execute(text("UPDATE jobs SET status='failed', updated_at=now() WHERE id=:id"), {"id": job_id})
        raise

    # ... dentro de run_analysis(), donde insertas en analyses:
    analysis_id = str(uuid.uuid4())
    with engine.begin() as conn:
        conn.execute(
            text("INSERT INTO analyses(id,job_id,exercise,reps,score,details) "
                 "VALUES (:id,:job,:ex,:r,:s,:d)"),
         {"id": analysis_id, "job": job_id, "ex": exercise,
             "r": result.get("reps"), "s": result.get("score"),
            "d": json.dumps(result.get("details"))}
        )

