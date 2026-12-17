"""Standalone metrics server entry point."""

import ssl
from argparse import ArgumentParser

from ._http import make_server
from .metrics import Metrics


def main(argv=None):
    from .server import MetricsAPI

    parser = ArgumentParser(prog="plattli-serve", description="Serve Plättli runs over HTTP.")
    parser.add_argument("--dataset", action="append", required=True, help="Visible root. Repeat to merge roots.")
    parser.add_argument("--hidden-dataset", action="append", default=[], help="Hidden root. Repeat for multiple roots.")
    parser.add_argument("--maxdepth", type=int, default=2, help="Maximum discovery depth (default 2).")
    parser.add_argument("--exclude", action="append", default=[], help="Glob to exclude from discovery. Repeatable.")
    parser.add_argument("--workers", type=int, default=8, help="Shared read workers (default 8).")
    parser.add_argument("--hot-tail-metric-budget", type=int, default=4096,
                        help="Maximum total manifest width for including live rows in auto mode (default 4096).")
    parser.add_argument("--host", default="127.0.0.1", help="Bind address (default 127.0.0.1).")
    parser.add_argument("--port", type=int, default=8080, help="Port (default 8080, use 0 for a free port).")
    parser.add_argument("--prefix", default="/api", help="API path (default /api).")
    parser.add_argument("--allow-origin", help="Allow browser requests from this origin. Use * to allow every origin.")
    parser.add_argument("--tls-cert", help="TLS certificate chain file.")
    parser.add_argument("--tls-key", help="TLS private key file.")
    args = parser.parse_args(argv)
    if bool(args.tls_cert) != bool(args.tls_key):
        parser.error("Use --tls-cert and --tls-key together.")
    if not 0 <= args.port <= 65535:
        parser.error("--port must be between 0 and 65535.")

    try:
        context = None
        if args.tls_cert:
            context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
            context.load_cert_chain(args.tls_cert, args.tls_key)
        with Metrics(roots=args.dataset, hidden_roots=args.hidden_dataset, max_depth=args.maxdepth,
                     exclude=args.exclude, workers=args.workers, hot_tail_metric_budget=args.hot_tail_metric_budget) as db:
            api = MetricsAPI(db, prefix=args.prefix)
            with make_server(api, args.host, args.port, allow_origin=args.allow_origin, tls_context=context) as server:
                host = f"[{args.host}]" if ":" in args.host else args.host
                print(f"Serving {'https' if context else 'http'}://{host}:{server.server_port}{api.prefix}", flush=True)
                server.serve_forever()
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
