# Image d'exécution du projet : image officielle Apache Spark 3.5.3 (Python 3)
# + bibliothèques Python utilisées pour les graphiques et les tableaux de résultats.
FROM spark:3.5.3-python3

USER root
RUN pip3 install --no-cache-dir numpy==1.24.4 pandas==2.0.3 matplotlib==3.7.5
COPY docker/log4j2.properties /opt/spark/conf/log4j2.properties
COPY docker/spark-defaults.conf /opt/spark/conf/spark-defaults.conf

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    MPLBACKEND=Agg \
    PATH="/opt/spark/bin:${PATH}"

WORKDIR /projet
