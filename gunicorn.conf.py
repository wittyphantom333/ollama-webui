# Vivus Portal gunicorn config
bind = "0.0.0.0:5050"
workers = 2
worker_class = "gthread"
threads = 8
timeout = 120
graceful_timeout = 30
accesslog = "-"
errorlog = "-"
loglevel = "info"
capture_output = True
preload_app = True
# %(D)s = request duration in microseconds; %({X-Forwarded-For}i)s = client IP forwarded by openresty
access_log_format = "%({X-Forwarded-For}i)s %(l)s %(u)s %(t)s \"%(r)s\" %(s)s %(b)s %(D)sus \"%(f)s\" \"%(a)s\""
