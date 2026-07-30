#!/bin/sh
set -e

case "$1" in
  api)
    exec uvicorn src.api.app:app --host 0.0.0.0 --port 8000
    ;;
  demo)
    exec streamlit run app/streamlit_app.py --server.address=0.0.0.0 --server.port=8501
    ;;
  *)
    exec "$@"
    ;;
esac
