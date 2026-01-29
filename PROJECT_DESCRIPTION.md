# Large-Scale Sensor Data Processing Pipeline for Autonomous Vehicles

**Year**: 2023 | **Domain**: Autonomous Driving | **Scale**: Petabyte-scale multi-sensor data

## Executive Summary

Architected and implemented a distributed data processing pipeline for autonomous driving sensor data using Apache Spark on AWS, reducing data preparation time by 70% and enabling continuous ML model training workflows. The system processed multi-modal sensor streams (LiDAR, camera, radar, IMU, GPS) from test fleet vehicles, generating automated ground truth labels via sensor fusion and SLAM techniques while maintaining data quality across 100+ TB daily ingestion rates.

---

## 1. Problem Statement

Autonomous vehicle development requires processing massive volumes of heterogeneous sensor data collected from test fleets. Each vehicle generates 1-5 TB of raw sensor data daily from multiple sensor modalities (LiDAR point clouds at 1-2M points/second, 6-8 cameras at 30 FPS, radar arrays at 13-15 Hz, high-frequency IMU/GPS at 100-200 Hz). Traditional single-node processing pipelines couldn't handle the scale—processing a single hour of driving data took 3+ hours sequentially. The existing workflow created critical bottlenecks: 100+ TB daily fleet ingestion required near-real-time processing, manual annotation teams could only label 500 scenes per day while 50,000+ scenes were collected daily, and sensor calibration drift issues were discovered only after expensive training runs failed on corrupted data.

The core challenge was building a distributed system that could handle petabyte-scale data while ensuring microsecond-precision temporal synchronization across sensors, maintaining data quality at scale, generating accurate automated labels to replace manual annotation, and providing dataset versioning for reproducible ML experiments. Ad-hoc scripts and vertical scaling couldn't meet these requirements—the system needed horizontal scalability, fault tolerance, and automated quality monitoring to support continuous model development for safety-critical autonomous driving features.

---

## 2. System Architecture & Data Flow

The pipeline followed an end-to-end architecture: fleet vehicles uploaded raw sensor data to AWS S3 (organized as `s3://bucket/year=YYYY/month=MM/day=DD/vehicle_id=XXX/sensor_type=YYY/`), AWS Glue performed initial schema validation and format conversion, Apache Spark on EMR executed distributed processing (sensor synchronization, SLAM-based localization, automated labeling, quality checks), processed data was written back to S3 in columnar Parquet format with hierarchical partitioning, and AWS Athena enabled interactive SQL queries for dataset generation and analytics. Spark was deployed on auto-scaling EMR clusters (10-100 nodes with spot instances for cost optimization), leveraging the embarrassingly parallel nature of sensor data—each driving scene could be processed independently, enabling 1,000+ hours of driving data to be processed in under 4 hours.

**Key Design Decisions**: (1) **Horizontal scaling via Spark** rather than vertical scaling—traded orchestration complexity for 40x throughput improvement and elastic scalability from 50 TB/month pilot to 3 PB/year production. (2) **Parquet with Snappy compression**—achieved 60-70% compression ratio vs. raw formats, enabled column-pruning for selective reads (e.g., loading only LiDAR point clouds without images), and provided native integration with Spark/Athena/PyTorch, reducing storage costs by 65% and improving query performance 10x. (3) **Hierarchical partitioning by date/vehicle/sensor**—enabled partition pruning where queries like "all LiDAR data from October 2023" scanned only 2% of total data, dramatically reducing query costs despite increasing S3 object count. (4) **Fault tolerance**—Spark's lineage-based recovery and S3 checkpointing of intermediate results (synchronized sensor streams) ensured pipeline reliability with 99.5% uptime.

---

## 3. Sensor Data Handling

The pipeline processed heterogeneous multi-modal sensor data: LiDAR (64-128 beam sensors at 10-20 Hz generating 1-2M points/second, ~50 GB/hour), cameras (6-8 units at 30 FPS, 1920x1200 resolution, ~30 GB/hour compressed), radar (multiple units at 13-15 Hz, ~2 GB/hour), and IMU/GPS (100-200 Hz pose/velocity data, ~500 MB/hour). The primary challenge was temporal synchronization—sensors operated at different frequencies with hardware-specific latencies, requiring microsecond-precision alignment for accurate automated labeling. AWS Glue performed initial validation (timestamp continuity, sensor data rate checks to detect dropped frames, schema conformance, file integrity via checksums), then Spark executed multi-stage synchronization: high-frequency sensors (IMU) were interpolated to LiDAR timestamps using cubic splines for smooth trajectories, cameras were matched via nearest-neighbor with max 50ms offset tolerance, and extrinsic calibration matrices were applied to transform sensor data into a unified coordinate frame.

**Spark Batch Processing Strategy**: Partitioned data by `(vehicle_id, date)` to ensure all sensor streams from a single drive session landed on the same executor, minimizing network shuffling. Broadcast joins distributed small calibration matrices (<10 MB) to all executors efficiently. Synchronized sensor streams were checkpointed to S3 as intermediate results—this traded 30% increased storage cost for 5x reduced recomputation cost when downstream jobs failed (break-even at ~3 pipeline runs). Each driving scene was split into 10-second segments for fine-grained parallelism, enabling Spark to distribute 1,000+ hours of driving data across 100 executors and process in under 4 hours. Memory management for large LiDAR point clouds used custom Parquet schemas with nested structs, lazy evaluation (materializing point clouds only when needed), and spatial partitioning (octree structures) to prevent executor OOM errors.

---

## 4. Automated Labeling & Ground Truth Generation

Manual annotation couldn't scale—teams labeled ~500 scenes/day while fleet generated 50,000+ scenes daily, creating a 100x throughput gap that blocked ML development. Implemented automated labeling pipeline combining SLAM-based localization and multi-modal sensor fusion. SLAM (Simultaneous Localization and Mapping) addressed GPS accuracy limitations—raw GPS provides 2-5m accuracy insufficient for ground truth bounding boxes, while SLAM using Generalized ICP (Iterative Closest Point) for LiDAR point cloud registration, loop closure detection for long trajectories, and pose graph optimization with GPS constraints achieved <10cm localization accuracy. The SLAM pipeline processed consecutive LiDAR scans to build a globally consistent point cloud map and refined vehicle trajectories, correcting odometry drift and providing high-precision coordinate frames for labeling.

Sensor fusion combined complementary strengths of each modality: LiDAR provided high spatial accuracy for 3D bounding boxes, cameras enabled semantic classification (vehicle vs. pedestrian), and radar contributed accurate velocity measurements via Doppler. The pipeline applied PointPillars for 3D object detection on LiDAR point clouds, YOLO for 2D detection on camera images, then performed late fusion with weighted non-maximum suppression (confidence threshold 0.7) to generate robust detections. Kalman filtering tracked objects across frames, maintaining consistent track IDs and predicting trajectories. Output labels included 3D bounding boxes (position, dimensions, orientation), object classes, velocity vectors, and confidence scores. Quality validation used cross-sensor consistency checks (LiDAR bboxes must align with camera 2D projections), physics-based rules (reject unrealistic accelerations), and 5% human spot-check sampling. The system achieved 92% accuracy vs. manual ground truth while processing 100x more data (50,000 scenes/day), eliminating $900K/year manual annotation costs.

---

## 5. Data Versioning & Quality Monitoring

Implemented multi-layered quality monitoring to detect calibration drift and data anomalies before they impacted ML training. Calibration drift detection monitored extrinsic calibration stability by projecting 3D LiDAR points to camera image planes and calculating reprojection errors on known landmarks (lane markers, traffic signs). Statistical anomaly detection triggered alerts when mean reprojection error exceeded historical baseline + 3 standard deviations, automatically flagging drives for recalibration. Additional checks included: sensor frame rate validation (detect dropped frames—cameras should be 30 FPS ±5%), timestamp outlier detection (non-monotonic or duplicate timestamps), sensor failure pattern identification (stuck camera pixels, LiDAR beam failures), and environmental condition flagging (low-visibility fog/sunlight affecting sensor quality). Daily Spark SQL jobs aggregated quality metrics (average LiDAR point density, IMU motion variability, calibration scores, object detection counts per frame) and generated reports distributed to data engineering teams. Real-time AWS SNS alerts were triggered for critical issues (sensor failures, calibration drift), and low-quality drives were automatically quarantined (flagged in metadata, excluded from training sets). This system reduced data quality incidents by 87% (from ~15/month to ~2/month), catching 95% of calibration drift issues before impacting training.

**Data Versioning & Reproducibility**: Implemented comprehensive dataset versioning with manifests stored in DynamoDB and queryable via Athena. Each dataset version (e.g., `v2023.10.15`) captured: parent version lineage, S3 pointers to raw drives with exclusion lists (drives failing quality checks), calibration version used, processing parameters (SLAM algorithm, detection model, confidence thresholds), dataset statistics (2.5M frames, 45M objects, class distribution), and validation results (92% automated label accuracy on 50K human-reviewed samples). Versioning enabled critical capabilities: ML teams could reproduce exact training datasets for specific model versions (essential for debugging regressions), A/B test model performance on identical datasets processed with different pipeline versions, maintain audit trails for safety-critical system compliance, and rollback to previous dataset versions if new processing introduced issues. This infrastructure supported continuous model development with reproducible experiments and traceable data lineage.

---

## 6. Performance Optimization

**Parallel Processing Architecture**: Migrated from sequential single-machine processing (1 drive = 1 hour data → 3 hours processing time, bottlenecked by I/O and CPU) to Spark on EMR with horizontal scaling (1,000 drives → 4 hours total, 750x throughput improvement). Key techniques included: EMR auto-scaling from 10 to 100 nodes based on queue depth, data locality optimization (co-located Spark executors with S3 data in same AWS region/AZ), fine-grained task parallelism (each drive partitioned into 10-second segments), and speculative execution to handle stragglers. Spark configuration optimizations: 32 GB executor memory with 4 cores each, adaptive query execution enabled (coalescing partitions dynamically), 256 MB optimal partition size, Kryo serializer for faster serialization, and dynamic allocation for elastic resource management. This enabled processing petabyte-scale data with 99.5% pipeline uptime.

**Storage Format Optimization**: Standardized on Parquet with Snappy compression—achieved 65% storage reduction (100 TB raw → 35 TB Parquet) and 93% query time reduction (120 min full scan → 3 min with column pruning). Parquet's columnar layout enabled reading only needed columns (e.g., timestamps + LiDAR points, skipping camera images), efficient encoding (run-length and dictionary encoding for repeated values), predicate pushdown (filtering at storage layer before loading data), and native splittability (each file processed by different executors). Hierarchical partitioning by `date/vehicle_id/sensor_type` enabled partition pruning where queries scanned <5% of total data (e.g., "all LiDAR data from October 2023" scanned only 2% vs. 100% without partitioning), balancing partition sizes at ~256 MB each to prevent skewed task execution. Trade-offs: increased S3 object count but dramatically reduced query costs and improved analytical performance 10x.

**Cost Optimization**: Monthly AWS costs for 100 TB processed: S3 storage $2,300, EMR compute (spot instances) $4,500, data transfer $900, Athena queries $200, totaling ~$7,900/month (down from $24,000/month pre-optimization). Key optimizations: 70% EMR cost savings via spot instances with interruption handling, S3 lifecycle policies transitioning raw data to Glacier after 90 days (70% storage cost reduction), Parquet compression (65% storage reduction), and Intelligent Tiering for infrequently accessed data. Strategic caching balanced storage vs. compute costs: SLAM trajectories cached in-memory (reused by multiple tasks), calibration matrices broadcasted to executors (small, frequently accessed), and synchronized sensor streams checkpointed to S3 (expensive to recompute, break-even at ~3 downstream uses).

---

## 7. Results & Impact

**Performance Improvements**: Reduced data preparation time by 70% (10 days → 3 days), increased processing throughput 40x (24 hours/day → 1,000 hours/day of driving data processed), cut storage costs by 68% ($7,200/month → $2,300/month for 100 TB through Parquet compression), improved query performance by 93% (45 min → 3 min via columnar storage and partitioning), scaled labeling throughput 100x (500 → 50,000 scenes/day through automation at 92% accuracy), and reduced data quality incidents by 87% (~15/month → ~2/month via automated monitoring). Total cost savings: $16,000/month in compute optimization (spot instances, right-sizing), $5,000/month in storage (compression, lifecycle policies), and $900K/year avoided manual labeling costs (replaced 15 FTE annotators). System scaled elastically from 50 TB/month pilot to 3 PB/year production with no architecture changes, automatically handling 5x traffic spikes during data collection events.

**Business Impact**: Transformed ML development velocity by enabling daily model training cadence—previously 2-3 week iterations (blocked on data preparation) became continuous experimentation, accelerating deployment of safety-critical features (emergency braking, pedestrian detection) by 5x. Automated anomaly detection caught 95% of calibration drift issues before impacting training, reducing model performance regressions due to bad data by 80%. Dataset versioning and reproducibility enabled rigorous A/B testing and model debugging with full lineage auditing for compliance. The pipeline achieved 99.5% uptime with automatic retry and failure handling, near-real-time latency (data collected today available for training tomorrow), and maintained 92% automated labeling accuracy validated on 50K human-reviewed samples. This infrastructure became the foundation for continuous model improvement, directly supporting autonomous vehicle safety validation and regulatory requirements.

---

## Technical Stack Summary

**Distributed Computing**: Apache Spark, AWS EMR, PySpark, Spark SQL

**Cloud Infrastructure**: AWS S3, AWS Glue, AWS Athena, AWS SNS, DynamoDB

**Data Formats**: Apache Parquet (Snappy compression), Protocol Buffers

**Sensor Processing**: Point Cloud Library (PCL), OpenCV, sensor fusion algorithms

**SLAM & Localization**: Generalized ICP, pose graph optimization, loop closure detection

**Object Detection**: PointPillars (LiDAR 3D), YOLO (camera 2D), Kalman filtering (tracking)

**Programming**: Python, SQL, bash scripting

**Monitoring**: AWS CloudWatch, custom metrics, SNS alerting

---

## Resume-Ready Bullet Points

**Concise Version for Resume**:

• Architected petabyte-scale distributed data pipeline using Apache Spark on AWS EMR for autonomous driving sensor data, processing 100+ TB daily from multi-modal sensors (LiDAR, camera, radar, IMU, GPS)

• Implemented automated ground truth generation via sensor fusion and SLAM techniques, achieving 100x labeling throughput (50K scenes/day) at 92% accuracy, eliminating $900K/year manual annotation costs

• Designed data versioning and quality monitoring system with automated calibration drift detection, reducing data quality incidents by 87% and enabling reproducible ML workflows

• Optimized processing pipeline through Parquet columnar storage, hierarchical partitioning, and parallel computing, reducing data preparation time by 70% (10 days → 3 days) and storage costs by 68%

• Enabled continuous ML development with daily model training cadence, accelerating experimentation velocity 5x and supporting deployment of safety-critical autonomous driving features

---

## Interview Discussion Points

### Architecture & Design Decisions

**Q: "Why Spark instead of other distributed processing frameworks?"**

**A**: "Spark provided the best balance of maturity, ecosystem support, and cloud integration for our use case. We evaluated Dask and Ray, but Spark's proven scalability at petabyte scale, native Parquet integration, and AWS EMR managed service reduced operational overhead. The trade-off was JVM overhead, but we mitigated this through Tungsten optimizations and Kryo serialization. For autonomous driving data where reliability is paramount, Spark's fault tolerance via lineage-based recovery was critical."

### Performance Optimization

**Q: "How did you achieve 70% data preparation time reduction?"**

**A**: "Multi-layered approach: First, Parquet with Snappy compression reduced I/O by 65% through columnar storage—we could read only timestamps and LiDAR points without loading camera images. Second, hierarchical partitioning by date/vehicle/sensor enabled partition pruning, cutting query scans from 100% to <5% of data. Third, horizontal scaling with Spark—moving from sequential to parallel processing gave us 750x throughput improvement. Fourth, strategic caching of expensive SLAM computations. We profiled every bottleneck systematically—I/O, CPU, network—and addressed each with targeted optimizations."

### Data Quality & Reliability

**Q: "How did you ensure data quality at petabyte scale?"**

**A**: "Built multi-layered validation: Schema validation at ingestion via Glue caught malformed data early. Statistical profiling detected anomalies—sudden drops in LiDAR point density signaled sensor failures. Calibration drift detection monitored reprojection errors; when mean exceeded baseline + 3 sigma, we automatically flagged drives for recalibration. Cross-sensor consistency checks ensured LiDAR bboxes aligned with camera projections. Physics-based rules rejected unrealistic accelerations. Finally, 5% human spot-check validation. The key was catching issues before they polluted training datasets—we reduced quality incidents from 15/month to 2/month."

### Trade-offs & Constraints

**Q: "What were the biggest trade-offs in your design?"**

**A**: "Primary trade-off was storage cost vs. compute cost. We checkpointed synchronized sensor streams to S3—this increased storage by 30% but reduced recomputation costs by 5x when jobs failed. Cost modeling showed break-even at 3 pipeline runs, well within our typical iteration count. Another trade-off was hierarchical partitioning—increased S3 object count but query performance improved 10x. We chose read-heavy optimization since analytics queries far outnumbered writes. Finally, automated labeling achieved 92% accuracy vs. 100% manual, but 100x throughput enabled much larger training datasets, ultimately improving model performance."

### Real-World Impact

**Q: "What was the most significant impact of this project?"**

**A**: "Enabling continuous ML development was transformative. Previously, data preparation took 10 days, creating long feedback loops. With 70% time reduction and automated labeling, we enabled daily training iterations. This accelerated deployment of safety-critical features like emergency braking and pedestrian detection by 5x. Quantitatively: $900K/year saved in labeling costs, 87% fewer data quality incidents, and 99.5% pipeline uptime. But the real impact was velocity—faster experimentation directly improved autonomous vehicle safety."

---

## Key Technical Challenges Solved

**1. Temporal Synchronization at Microsecond Precision**: Different sensors operated at different frequencies (LiDAR 10-20 Hz, cameras 30 FPS, IMU 100-200 Hz) with hardware latencies. Implemented NTP-synchronized time servers on vehicles, GPS PPS signal correction, and cubic spline interpolation for high-frequency sensors aligned to LiDAR timestamps.

**2. Spark Memory Management for Large Point Clouds**: LiDAR point clouds (1-2M points/scan) caused executor OOM errors. Solved via custom Parquet schemas with nested structs, lazy evaluation (materializing only when needed), and spatial octree partitioning for selective loading.

**3. Sensor Calibration Drift at Fleet Scale**: Extrinsic calibration degrades due to vibration/thermal expansion. Built online validation using reprojection error monitoring on landmarks, automated re-calibration pipeline triggered by drift detection, and per-drive quality scores stored in metadata.

**4. Class Imbalance in Long-Tail Scenarios**: Rare events (emergency vehicles, construction zones) underrepresented. Implemented metadata tagging for scenario types, weighted sampling strategies for training set generation, and active learning feedback loop where model failures triggered targeted data collection.

---

*This description is optimized for senior-level technical interviews, portfolio case studies, and resume content. Each section provides 1-2 concise paragraphs with concrete technical details, quantifiable results, and engineering trade-offs.*
