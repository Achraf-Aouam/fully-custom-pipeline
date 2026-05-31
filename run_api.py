import uvicorn
import os
import argparse
import sys

# Add project root to path
sys.path.append(os.getcwd())


def main():
    parser = argparse.ArgumentParser(description="Start the Pipeline API Server")
    parser.add_argument("--host", default="0.0.0.0", help="Host to bind to")
    parser.add_argument("--port", type=int, default=8000, help="Port to bind to")
    parser.add_argument("--preset", default="high_quality", help="Pipeline preset to use")
    parser.add_argument("--num-workers", type=int, default=1, help="Number of workers")
    parser.add_argument(
        "--db-path", default="output/pipeline_jobs.db", help="Path to SQLite DB"
    )
    parser.add_argument(
        "--queue-maxsize", type=int, default=100, help="Input queue capacity"
    )

    args = parser.parse_args()

    os.environ["PIPELINE_PRESET"] = args.preset
    os.environ["PIPELINE_NUM_WORKERS"] = str(args.num_workers)
    os.environ["PIPELINE_DB_PATH"] = args.db_path
    os.environ["PIPELINE_QUEUE_MAXSIZE"] = str(args.queue_maxsize)

    print(f"Starting server on {args.host}:{args.port} with preset '{args.preset}'")
    uvicorn.run("pipeline.api.main:app", host=args.host, port=args.port, reload=False)


if __name__ == "__main__":
    main()
