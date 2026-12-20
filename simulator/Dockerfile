FROM pytorch/pytorch:2.5.1-cuda12.4-cudnn9-runtime

WORKDIR /app

ENV PYTHONUNBUFFERED=1

COPY stress_scenarios.py .

ENTRYPOINT ["python3", "stress_scenarios.py"]
CMD ["--mode", "compute", "--duration", "180"]
