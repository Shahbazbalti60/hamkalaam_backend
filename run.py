import os

from app import create_app

app = create_app()

HOST = '0.0.0.0'
PORT = 5000


def debug_on():
    """DEBUG in .env: 1/true/yes/on = debug mode. Anything else (or missing) = off."""
    return (os.environ.get('DEBUG') or '').strip().lower() in ('1', 'true', 'yes', 'on')


if __name__ == '__main__':
    if debug_on():
        print(f'HamKalaam server: debug ON (Flask development server) on port {PORT}', flush=True)
        app.run(debug=True, host=HOST, port=PORT)
    else:
        from waitress import serve
        print(f'HamKalaam server: debug OFF (waitress, 8 threads) on port {PORT}', flush=True)
        serve(app, host=HOST, port=PORT, threads=8)
