"""Tek giriş noktası: `uv run ddt --role master|worker ...`"""
import argparse
import os


def main() -> None:
    p = argparse.ArgumentParser(prog="ddt", description="Dağıtık eğitim düğümü")
    p.add_argument("--role", choices=["master", "worker"], required=True)
    p.add_argument("--host", default="0.0.0.0", help="dinlenecek adres (tailnet IP'si veya 0.0.0.0)")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--name", default=None, help="düğüm adı (varsayılan: hostname)")
    p.add_argument("--master", default=None, help="worker için ana düğüm adresi, ör. http://100.113.135.71:8000")
    p.add_argument("--advertise", default=None,
                   help="worker: ana düğümün bu worker'a ulaşacağı adres, ör. http://10.10.0.4:8000 "
                        "(varsayılan: ana düğüme giden yoldaki yerel IP)")
    p.add_argument("--threads", type=int, default=4, help="torch intra-op thread sayısı (K-031)")
    args = p.parse_args()

    import torch

    torch.set_num_threads(args.threads)
    name = args.name or os.uname().nodename

    if args.role == "worker":
        import uvicorn

        from ddt.worker.app import create_app
        from ddt.worker.health import advertise_url

        url = args.advertise or advertise_url(args.host, args.port, args.master)
        app = create_app(name=name, master=args.master, url=url)
        # K-028: tek process, workers=1
        uvicorn.run(app, host=args.host, port=args.port, workers=1)
    else:
        from ddt.master import run

        run(args, name=name)


if __name__ == "__main__":
    main()
