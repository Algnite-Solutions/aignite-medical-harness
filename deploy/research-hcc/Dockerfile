# Extend the current AMA scientific environment; no patients or author bundle.
ARG SCIENCE_BASE=ama-scientific-research:swerex-1.4.0
FROM ${SCIENCE_BASE}
USER 0:0
COPY sources.lock.json debian.lock.json /opt/ama/hcc/
COPY vendor /opt/ama/hcc/vendor
COPY verify.py /opt/ama/hcc/verify.py
RUN python /opt/ama/hcc/verify.py sources \
    && dpkg --unpack /opt/ama/hcc/vendor/*.deb \
    && dpkg --configure -a \
    && R CMD INSTALL /opt/ama/hcc/vendor/prettyGraphs_2.2.0.tar.gz \
    && R CMD INSTALL /opt/ama/hcc/vendor/ExPosition_2.11.0.tar.gz \
    && R CMD INSTALL /opt/ama/hcc/vendor/alluvial_0.1-2.tar.gz \
    && R CMD INSTALL /opt/ama/hcc/vendor/SNFtool_2.3.1.tar.gz \
    && python /opt/ama/hcc/verify.py versions \
    && pip freeze > /opt/ama/hcc/python-installed.txt \
    && dpkg-query -W > /opt/ama/hcc/debian-installed.txt \
    && Rscript --vanilla -e 'write.csv(installed.packages()[,c("Package","Version","Built")], "/opt/ama/hcc/r-installed.csv",row.names=FALSE)' \
    && rm -rf /opt/ama/hcc/vendor /var/lib/apt/lists/*
USER 1000:1000
WORKDIR /work
