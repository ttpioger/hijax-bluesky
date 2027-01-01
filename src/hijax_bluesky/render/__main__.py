"""Show the flights of a flight file, or write one as a video.

    python -m hijax_bluesky.render flights.zip
    python -m hijax_bluesky.render flights.zip --flight 0 --out flight.mp4
"""

import argparse

from . import scene
from .flight import FlightFile, FlightFileError
from .video import save_video


def main(argv=None):
    p = argparse.ArgumentParser(prog="python -m hijax_bluesky.render", description=__doc__.split("\n")[0])
    p.add_argument("file", help="a flight file (.zip)")
    p.add_argument("--flight", type=int, default=0, help="number of the flight (default 0)")
    p.add_argument("--out", help="name of the video, .mp4 or .gif. Without it the command lists the flights")
    p.add_argument("--speed", type=float, default=scene.PICTURES_PER_SECOND,
                   help="simulator updates per second of video (default 120)")
    p.add_argument("--fps", type=float, help="pictures per second (default: MP4 30, GIF 25)")
    args = p.parse_args(argv)
    try:
        if args.out:
            n = save_video(args.file, args.out, args.flight, args.speed, args.fps)
            print(f"{args.out}: {n} pictures")
            return
        for i, f in enumerate(FlightFile(args.file).index["flights"]):
            reward = sum(f["total_reward"])
            print(f"{i}: {f['task']}, seed {f['seed']}, episode {f['episode']}, {f['result']}, "
                  f"{f['decisions']} decisions, {f['time']:g} s, total reward {reward:.3f}")
    except (FlightFileError, IndexError, ValueError, ImportError, OSError) as error:
        p.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
