import os, redis, rq

if __name__ == "__main__":
    conn = redis.from_url(os.getenv("REDIS_URL"))
    with rq.Connection(conn):
        w = rq.Worker(["fitai"])
        w.work(with_scheduler=True)
