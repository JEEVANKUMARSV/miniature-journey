FROM python:3.10-slim

WORKDIR /app
COPY requirements.txt /app/
RUN pip install --no-cache-dir -r requirements.txt

COPY . /app
ENV TOTAL_TIMESTEPS=100000
CMD ["python", "train.py"]
