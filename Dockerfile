FROM python:3.13-slim
WORKDIR /app
COPY inference_proxy.py .
USER 65534:65534
EXPOSE 8080
CMD ["python", "-B", "inference_proxy.py"]
