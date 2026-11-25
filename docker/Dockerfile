FROM python:3.12-slim
RUN pip install --no-cache-dir scapy==2.6.1
WORKDIR /lab
COPY lab_node.py /lab/lab_node.py
ENTRYPOINT ["python", "-u", "/lab/lab_node.py"]
