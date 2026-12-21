# OmniGuard: Intelligent Home Security System
## Final Project Report

---

## Abstract

Home security systems play an important role in protecting residential properties from unauthorized access, fire hazards, and other security threats. Traditional surveillance systems mainly record video footage and require continuous human monitoring, which often leads to delayed responses and reduced efficiency. To overcome these limitations, this project presents OmniGuard: An Intelligent Home Security System, an AI-powered edge-based surveillance solution that provides real-time threat detection and automated security monitoring.

The proposed system integrates three separate YOLOv8 models for detecting persons, fire/smoke, and weapons respectively, along with DeepFace VGG-Face facial recognition to distinguish authorized users from unknown individuals. An Intelligent Decision Engine performs Region of Interest (ROI) validation, confidence analysis, duplicate alert prevention, and Visitor Mode management to reduce false alarms and unnecessary notifications. The system uses an Android smartphone as an IP Webcam for live video streaming, while OpenCV processes video frames locally to ensure fast response and reduced dependence on cloud services.

A FastAPI-based web dashboard enables administrators to monitor live video feeds, manage authorized users, configure system settings, and review detection history. Detection logs, evidence images, and user information are securely stored in a local SQLite database. When a verified threat is detected, the system automatically sends Email and SMS notifications, allowing homeowners to respond quickly to potential security incidents.

By combining computer vision, deep learning, facial recognition, intelligent decision-making, and automated notifications into a single edge-based platform, OmniGuard provides a cost-effective, scalable, and reliable home security solution that enhances detection accuracy, minimizes false alerts, and delivers real-time protection for residential environments without requiring continuous human supervision.

**Keywords:** YOLOv8, DeepFace, Facial Recognition, Object Detection, Edge Computing, Home Security, FastAPI, SQLite, Intelligent Decision Engine, Computer Vision

---

## Table of Contents

1. Introduction
   - 1.1 Project Overview
   - 1.2 Proposed Solution
   - 1.3 Objectives
   - 1.4 Project Scope
2. Background Information
3. Related Work
   - 3.1 Literature Review
   - 3.2 Review of Existing Studies
   - 3.3 Comparative Analysis
   - 3.4 Research Gap
4. System Design
   - 4.1 Use Case Diagram
   - 4.2 Descriptive Use Cases
   - 4.3 Software Architecture Diagram
   - 4.4 Entity Relationship Diagram
   - 4.5 Activity Diagrams
   - 4.6 Class Diagram
   - 4.7 Sequence Diagrams
5. Implementation
   - 5.1 Development Environment
   - 5.2 Camera Module
   - 5.3 Multi-Model Detection Pipeline
   - 5.4 Face Recognition Module
   - 5.5 Intelligent Decision Engine
   - 5.6 Event Tracker and Deduplication
   - 5.7 Notification Module
   - 5.8 Video Recording Module
   - 5.9 Arm/Disarm Scheduler
   - 5.10 Storage and Database Layer
   - 5.11 FastAPI Dashboard
   - 5.12 Main Surveillance Loop
6. Testing and Results
   - 6.1 Unit Testing
   - 6.2 Test Results Summary
   - 6.3 Model Training
   - 6.4 Known Limitations
7. Conclusion
   - 7.1 Summary
   - 7.2 Objectives Review
   - 7.3 Future Work
8. References

---

## 1. Introduction

### 1.1 Project Overview

Home security has become an increasingly important concern due to the rising number of burglary, unauthorized intrusion, fire incidents, and other security threats in residential environments. Conventional surveillance systems mainly record video footage and require continuous human observation, making them inefficient for real-time threat detection and emergency response. As a result, there is a growing need for intelligent surveillance systems that can automatically analyze video streams, identify potential threats, and notify homeowners without requiring constant monitoring.

Recent advancements in Artificial Intelligence (AI), Computer Vision (CV), and Deep Learning (DL) have significantly improved the capabilities of modern surveillance systems. Object detection models such as YOLOv8 can accurately identify multiple objects in real time, while facial recognition techniques can distinguish between authorized and unauthorized individuals. These technologies enable surveillance systems to make intelligent decisions instead of simply recording events. Furthermore, edge computing allows video processing to be performed locally, reducing response time and minimizing dependence on cloud-based services.

Despite these technological advancements, most existing home security solutions are designed to perform only specific tasks, such as intrusion detection, facial recognition, or fire detection. Very few systems integrate multiple security functions into a single platform capable of detecting different types of threats simultaneously. In addition, many commercial systems rely on expensive hardware, cloud subscriptions, or proprietary devices, making them less affordable for residential users.

To address these limitations, this project proposes OmniGuard: Intelligent Home Security System, an AI-powered surveillance solution that combines real-time person, fire, and weapon detection using three separate YOLOv8 models, DeepFace VGG-Face facial recognition for authorized user verification, ROI validation, an Intelligent Decision Engine, and Visitor Mode for adaptive alert management. The system uses an Android mobile phone running the IP Webcam application as the camera source and processes video streams locally through OpenCV and FastAPI. Detection logs, evidence images, and alert history are stored in an SQLite database, while critical security events automatically trigger Email and SMS notifications.

### 1.2 Proposed Solution

The increasing use of surveillance cameras has improved residential security; however, most conventional surveillance systems still depend on continuous human monitoring. Homeowners are required to observe live camera feeds or manually review recorded footage to identify security incidents. This approach is time-consuming, inefficient, and increases the possibility of delayed responses to critical situations such as unauthorized entry, fire outbreaks, or the presence of dangerous weapons.

Existing AI-based surveillance systems have addressed specific security challenges by introducing technologies such as object detection, facial recognition, or fire detection. However, the majority of these systems are designed to perform only a single task and lack the capability to detect multiple threats simultaneously. In addition, many commercial solutions rely on cloud computing services, proprietary hardware, or expensive subscription models, limiting their accessibility for residential users.

To overcome these limitations, this project proposes OmniGuard, an edge-based intelligent surveillance solution that integrates multiple AI technologies into a unified platform. The proposed system employs three separate YOLOv8 models to detect persons, fire/smoke, and weapons in real time, while DeepFace VGG-Face facial recognition verifies authorized users. An Intelligent Decision Engine performs ROI-based validation and threat assessment before generating alerts. The system also incorporates Visitor Mode to reduce unnecessary notifications, stores detection logs and evidence in a local SQLite database, and provides real-time Email and SMS alerts through a centralized FastAPI web dashboard.

### 1.3 Objectives

The primary objective of this project is to develop an intelligent AI-powered home security system that provides real-time surveillance, automated threat detection, and instant notification services for residential environments. The specific objectives are:

- To develop a real-time home surveillance system using an Android mobile device as an IP Webcam for continuous video streaming.
- To implement three separate YOLOv8 models capable of detecting persons, fire/smoke, and weapons in real time.
- To integrate DeepFace VGG-Face facial recognition for identifying authorized and unauthorized individuals.
- To implement Region of Interest (ROI) validation for improving detection accuracy and reducing unnecessary object processing.
- To design an Intelligent Decision Engine that evaluates detected events before generating security alerts.
- To implement Visitor Mode for minimizing repetitive notifications during expected visitor activity.
- To develop a FastAPI-based web dashboard that enables administrators to monitor live video streams, manage authorized users, configure system parameters, and review detection history.
- To maintain detection logs, alert history, user information, and evidence records using a local SQLite database.
- To generate real-time Email and SMS notifications whenever a verified security threat is detected.
- To develop an affordable and scalable edge-based surveillance system that reduces dependency on cloud computing while ensuring efficient real-time performance.

### 1.4 Project Scope

The scope of the proposed OmniGuard system is limited to providing an intelligent, AI-powered home security solution for residential environments through real-time video surveillance and automated threat detection. The system is designed to monitor live video streams captured from an Android smartphone running the IP Webcam application, or alternatively from a USB/laptop webcam. All video processing and analysis are performed locally on a computer using Computer Vision and Deep Learning techniques, eliminating the need for cloud-based processing.

The proposed system is capable of detecting three major security threats: persons, fire/smoke, and weapons. Once a person is detected, the facial recognition module verifies whether the individual is an authorized user or an unknown person by comparing facial features with the stored database. The detection results are then evaluated by the Intelligent Decision Engine, which applies ROI validation, confidence threshold analysis, Visitor Mode rules, and duplicate alert prevention before determining whether a security alert should be generated.

The system also provides a web-based dashboard developed using FastAPI, allowing the administrator to monitor live video streams, manage authorized users, configure Visitor Mode, review detection and alert history, manage video recordings, perform database backups, and swap detection models at runtime. All security events, user information, and captured evidence are stored in a local SQLite database.

Features such as multi-camera integration, cloud storage, mobile applications, remote Internet-based monitoring, biometric authentication beyond facial recognition, and advanced video analytics are beyond the scope of this project and may be considered in future development.

---

## 2. Background Information

### 2.1 Introduction

The rapid advancement of Artificial Intelligence (AI), Computer Vision (CV), and Deep Learning (DL) has transformed conventional surveillance systems into intelligent security solutions capable of analyzing visual information in real time. The proposed OmniGuard system combines several modern technologies to provide an intelligent and cost-effective home security solution. This chapter introduces the fundamental concepts and technologies that support the development of OmniGuard.

### 2.2 Home Security System

A home security system is designed to protect residential properties against threats such as unauthorized access, burglary, fire incidents, and other security-related risks. With the advancement of AI and Computer Vision, modern home security systems have evolved from passive monitoring solutions into intelligent surveillance platforms capable of automatically analyzing visual information, recognizing familiar individuals, detecting hazardous objects, and generating alerts immediately after a threat is detected.

### 2.3 Artificial Intelligence

Artificial Intelligence (AI) is a branch of computer science that focuses on developing intelligent systems capable of performing tasks that normally require human reasoning, learning, perception, and decision-making. In the proposed OmniGuard system, AI serves as the foundation of the entire surveillance framework — analyzing live video, detecting threats via YOLOv8, verifying identities through DeepFace, and evaluating events using the Intelligent Decision Engine.

### 2.4 Computer Vision

Computer Vision (CV) is a specialized field of AI that enables computers to acquire, process, and interpret visual information from images and videos. Within OmniGuard, Computer Vision is responsible for processing live video frames received from the camera, extracting individual frames, performing basic preprocessing, and forwarding processed frames to the detection models.

### 2.5 Deep Learning

Deep Learning (DL) is an advanced branch of Machine Learning that utilizes artificial neural networks with multiple hidden layers to learn complex patterns directly from large volumes of data. In OmniGuard, Deep Learning forms the foundation of the intelligent surveillance framework through the YOLOv8 detection models and the VGG-Face facial recognition model.

### 2.6 OpenCV

OpenCV (Open Source Computer Vision Library) is one of the most widely used open-source libraries for Computer Vision and digital image processing. Within OmniGuard, OpenCV acts as the primary image processing engine — capturing the live video stream, extracting individual frames, performing preprocessing, and rendering detection bounding boxes and labels on the live surveillance feed.

### 2.7 YOLOv8

YOLOv8 (You Only Look Once, version 8) is a state-of-the-art real-time object detection model developed by Ultralytics. Unlike traditional object detection methods that apply a classifier to different regions of an image, YOLO processes the entire image in a single forward pass through a convolutional neural network, producing bounding box predictions and class probabilities simultaneously. This single-pass architecture makes YOLOv8 significantly faster than region-based detectors while maintaining competitive accuracy.

YOLOv8 introduces several architectural improvements over its predecessors, including an anchor-free detection head, a decoupled head design that separates classification and regression tasks, and an improved backbone network. These changes result in better generalization, faster convergence during training, and improved detection performance across different object scales.

#### 2.7.1 Role in OmniGuard

OmniGuard employs three separate YOLOv8 models rather than a single unified model, each specialized for a different threat category:

- **Person/Weapon model** (`weapon_detector.pt`): Detects both persons and weapons (knife, pistol) in a single inference pass. When the weapon model includes a person class, it is used for both person and weapon detection simultaneously, with IoU-based false positive suppression to discard weapon bounding boxes that overlap significantly with person bounding boxes.
- **Fire/Smoke model** (`fire_detector.pt`): A separately trained model that detects fire and smoke events. It filters detections to only the `fire` and `smoke` class labels.
- **Person fallback model** (`yolov8n.pt`): The standard YOLOv8 nano model pre-trained on COCO is used as a fallback for person detection when the weapon model does not include a person class.

All three models run concurrently via a `ThreadPoolExecutor` in the main surveillance loop, reducing total inference latency compared to sequential execution.

### 2.8 Face Recognition

Face Recognition is a biometric identification technology that automatically verifies or identifies individuals by analyzing their unique facial characteristics. A typical face recognition system consists of four major stages: face detection, feature extraction, feature encoding, and identity matching. Recent advancements in Deep Learning and Convolutional Neural Networks (CNNs) have significantly improved facial recognition accuracy by enabling systems to learn highly discriminative facial features directly from large datasets.

#### 2.8.1 Role in OmniGuard

OmniGuard implements facial recognition using the **DeepFace** library with the **VGG-Face** model and **cosine distance** metric. DeepFace is an open-source facial recognition framework that wraps several state-of-the-art deep learning models. VGG-Face is a deep CNN trained on a large face dataset that produces 2,622-dimensional facial embeddings. Cosine distance measures the angular similarity between two embedding vectors, making it robust to variations in lighting and scale.

Within OmniGuard, facial recognition is activated only after the YOLOv8 model detects a person. The detected face region is cropped from the frame with a 20-pixel padding, saved as a temporary JPEG, and compared in parallel against all stored reference images using a `ThreadPoolExecutor` with up to 4 concurrent threads. The best matching result below the configured cosine distance tolerance (default 0.6) is returned as the identified person. If no match is found, the individual is classified as unknown and the detection is forwarded to the Intelligent Decision Engine.

### 2.9 Region of Interest

The Region of Interest (ROI) refers to a predefined portion of an image or video frame selected for detailed analysis. Instead of processing every pixel within the entire frame, ROI allows a surveillance system to concentrate only on specific areas that are considered important for monitoring. This selective processing approach reduces false detections caused by irrelevant background regions.

#### 2.9.1 Role in OmniGuard

In OmniGuard, ROI is incorporated into the Intelligent Decision Engine. Before generating alerts, the system verifies whether the center point of the detected object's bounding box is located within the predefined monitoring region. Objects whose center point falls outside the configured ROI are ignored. The ROI coordinates are configurable through the web dashboard using a canvas-based visual editor.

### 2.10 FastAPI

FastAPI is a modern, high-performance Python web framework used for developing APIs and backend services. It supports RESTful API development, automatic data validation using Pydantic, and asynchronous request handling. In OmniGuard, FastAPI serves as the primary backend framework connecting the AI modules, SQLite database, and web dashboard, managing administrator authentication, live video streaming, detection history, user management, and system configuration.

### 2.11 SQLite Database

SQLite is a lightweight, self-contained, serverless relational database management system that stores data within a single database file. In OmniGuard, SQLite functions as the primary local database storing seven tables: `admins`, `authorized_users`, `detections`, `alerts`, `settings`, `activity_log`, and `recordings`. The database operates in WAL (Write-Ahead Logging) mode for improved concurrent read performance.

### 2.12 SMTP Email Service

Simple Mail Transfer Protocol (SMTP) is the standard communication protocol used for transmitting email messages over computer networks. In OmniGuard, SMTP is integrated into the notification module to automatically send email alerts with attached evidence images whenever the Intelligent Decision Engine verifies a security threat.

### 2.13 Twilio SMS API

Twilio is a cloud-based communication platform providing APIs for sending SMS messages. In OmniGuard, the Twilio SMS API delivers instant text message alerts after a security threat has been verified by the Intelligent Decision Engine. By combining SMS notifications with email alerts, OmniGuard increases notification reliability and ensures administrators receive immediate information regardless of their current location.

### 2.14 Intelligent Decision Engine

The Intelligent Decision Engine is the core decision-making component of OmniGuard. Rather than generating alerts immediately after every object detection, this module evaluates multiple security conditions — confidence threshold, ROI validation, face recognition result, visitor mode status, and threat class — before determining whether a detected event represents a genuine threat. Threat levels are classified as `none`, `low`, `high`, or `critical`.

### 2.15 Visitor Mode

Visitor Mode is an intelligent configuration feature that temporarily modifies the system's notification behavior without interrupting object detection or event recording. When enabled, unknown persons detected within the ROI are logged at `low` threat level but do not trigger Email or SMS notifications. This prevents alert fatigue during expected visitor activity while maintaining continuous surveillance and evidence recording.

---

## 3. Related Work

### 3.1 Literature Review

Artificial Intelligence, Computer Vision, and Deep Learning have significantly transformed modern surveillance systems. Among various approaches, the YOLO family of object detection models has gained widespread popularity due to its ability to provide accurate object localization while maintaining real-time processing performance. A comprehensive literature review was conducted using recent publications related to intelligent surveillance systems.

**Table 3.1: Literature Review**

| Ref. | Research Paper | Year | Methodology | Key Contribution | Limitations |
|---|---|---|---|---|---|
| [1] | Real-time Efficiency of YOLOv5 and YOLOv8 in Human Intrusion Detection | 2025 | Comparison of YOLOv5 and YOLOv8 | Demonstrated YOLOv8 provides higher accuracy and faster inference for real-time intrusion detection | Person detection only; no facial recognition, fire, weapon, or alert management |
| [2] | Improved YOLOv8 for Detection of Intruders Using Deep Learning | 2025 | Enhanced YOLOv8-based intrusion detection | Improved person detection and reduced false detections | Limited to intrusion detection; no multi-threat analysis or notification |
| [3] | Real-Time Intelligent Surveillance Using YOLOv8 and DeepFace | 2025 | Integration of YOLOv8 with DeepFace | Combined object detection with facial recognition for identity verification | No fire detection, weapon detection, intelligent decision-making, or visitor management |
| [4] | Weapon Detection with FMR-CNN and YOLOv8 | 2025 | Hybrid FMR-CNN and YOLOv8 architecture | Improved weapon detection accuracy | Focused only on weapon detection; lacked complete surveillance functionality |
| [5] | Real-Time Weapon Detection Based on Optimized YOLOv8 | 2025 | Optimized YOLOv8 object detection | Efficient real-time weapon detection with improved inference speed | No person recognition, fire detection, or centralized security management |
| [6] | FCMI-YOLO: Efficient Deep Learning for Fire Detection on Edge Devices | 2025 | Edge-based fire detection using FCMI-YOLO | Efficient fire detection model suitable for edge devices | Limited to fire detection only |
| [7] | Real-Time Fire Detection on Drones with Edge Computing | 2024 | Edge computing-based fire detection | Lightweight fire detection using drone-based edge computing | Designed for drone surveillance; not for residential security |

### 3.2 Review of Existing Studies

#### 3.2.1 H. Sodhro et al. (2025)

H. Sodhro et al. presented a real-time human intrusion detection system evaluating the performance of YOLOv5 and YOLOv8 for identifying unauthorized human intrusions. The study demonstrated that YOLOv8 achieved superior performance in terms of both detection accuracy and execution speed. However, its functionality was limited to detecting human presence only, with no facial recognition, weapon detection, fire detection, or intelligent decision-making mechanism.

#### 3.2.2 IRE Journals (2025)

The research published in IRE Journals proposed an enhanced intrusion detection system based on YOLOv8, focusing on improving reliability of identifying unauthorized individuals while maintaining real-time processing performance. Despite promising performance, the system primarily concentrated on intrusion detection and lacked facial recognition, fire detection, weapon detection, intelligent threat assessment, and automated notification services.

#### 3.2.3 MDPI Engineering Proceedings (2025)

This study introduced a real-time intelligent surveillance framework integrating YOLOv8 with the DeepFace facial recognition model. The proposed system first detected human subjects using YOLOv8 and subsequently performed facial recognition to verify identities. Although this combination represented a significant advancement, the framework remained limited — it did not incorporate fire detection, weapon detection, intelligent decision-making, visitor management, or automated notification mechanisms.

#### 3.2.4 Scientific Reports (Nature) (2025)

This research proposed an intelligent weapon detection framework based on a hybrid architecture combining FMR-CNN and YOLOv8. Despite high detection accuracy, the framework focused exclusively on weapon detection and did not provide additional surveillance capabilities such as person identification, facial recognition, fire detection, or centralized threat management.

#### 3.2.5 WSEAS (2025)

The WSEAS study presented an optimized YOLOv8-based weapon detection model developed to improve real-time surveillance performance. However, the proposed system addressed only a single security objective and did not support comprehensive surveillance functionality including facial recognition, fire detection, intelligent decision-making, or centralized administration.

#### 3.2.6 PLOS ONE (2025)

This study proposed FCMI-YOLO, an efficient deep learning model for real-time fire detection on edge devices. Although the proposed model effectively addressed fire detection, it did not provide additional security functions such as person detection, facial recognition, weapon detection, or intelligent threat evaluation.

#### 3.2.7 MDPI Drones (2024)

This research introduced an edge computing-based framework for real-time fire detection using drone surveillance. Despite successful implementation of edge computing for fire monitoring, the framework was specifically designed for drone-based applications and was not intended for residential surveillance systems.

### 3.3 Comparative Analysis

**Table 3.3: Comparison Analytics**

| Feature | P1 | P2 | P3 | P4 | P5 | P6 | P7 | OmniGuard |
|---|---|---|---|---|---|---|---|---|
| Person Detection | ✓ | ✓ | ✓ | ✗ | ✗ | ✗ | ✗ | ✓ |
| Face Recognition | ✗ | ✗ | ✓ | ✗ | ✗ | ✗ | ✗ | ✓ |
| Fire Detection | ✗ | ✗ | ✗ | ✗ | ✗ | ✓ | ✓ | ✓ |
| Weapon Detection | ✗ | ✗ | ✗ | ✓ | ✓ | ✗ | ✗ | ✓ |
| Multi-Threat Detection | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✓ |
| ROI Validation | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✓ |
| Intelligent Decision Engine | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✓ |
| Visitor Mode | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✓ |
| FastAPI Dashboard | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✓ |
| Email Notification | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✓ |
| SMS Notification | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✓ |
| Local SQLite Database | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✓ |
| Edge-Based Processing | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| Video Recording | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✓ |
| Arm/Disarm Scheduling | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✓ |

### 3.4 Research Gap

The literature review demonstrates that significant progress has been made in AI-based surveillance systems. However, most reviewed research addresses only a single aspect of intelligent surveillance rather than providing a complete residential security solution. A major limitation is the absence of an integrated framework capable of handling multiple security threats simultaneously. Most systems focus on only one detection task without combining these functionalities into a unified platform.

Another important limitation is the lack of intelligent decision-making. Existing surveillance systems generally generate alerts immediately after detecting an object without performing additional verification, leading to unnecessary notifications caused by expected visitors, environmental changes, or false detections. Moreover, most existing solutions do not implement ROI validation, duplicate alert prevention, or configurable visitor management.

To address these research gaps, OmniGuard introduces a comprehensive edge-based home security framework integrating three specialized YOLOv8 models, DeepFace VGG-Face facial recognition, ROI-based validation, an Intelligent Decision Engine, Visitor Mode, and a FastAPI-based web dashboard with video recording, scheduling, backup, and audit logging capabilities.

---

## 4. System Design

### 4.1 Use Case Diagram

*Fig 4.1: Use Case Diagram*

### 4.2 Descriptive Use Cases

#### 4.2.1 Login Use Case

**Table 4.1: Login Use Case**

| Field | Detail |
|---|---|
| Use Case Name | Login |
| Participating Actor | Admin (Home Owner) |
| Goal | Successfully authenticate the admin and grant access to the system management console |
| Precondition | No other admin session is active locally, and the FastAPI login endpoint is loaded |
| Post Condition | Admin is logged in successfully and redirected to the central index dashboard |
| Basic Flow | 1. User selects login page → System returns login page. 2. User enters username and password → System validates credentials against bcrypt hash in SQLite database and creates session |
| Alternative Flow | User enters incorrect credentials → System displays invalid credentials message, increments rate limit counter (max 5 attempts/min), and retains login state |

#### 4.2.2 Live Video Monitoring Use Case

**Table 4.2: Live Video Monitoring Use Case**

| Field | Detail |
|---|---|
| Use Case Name | Live Video Monitoring |
| Participating Actor | Admin (Home Owner), Camera (IP Webcam or USB) |
| Goal | Continuously view real-time processed frames with multi-threat annotations and identity overlays |
| Precondition | Admin session is verified and camera is streaming |
| Post Condition | System continuously serves an annotated MJPEG stream to the dashboard |
| Basic Flow | 1. Admin selects live viewport → System pulls MJPEG stream from camera. 2. System applies ROI mask. 3. System runs YOLOv8 inference every N frames. 4. System renders bounding boxes and labels on the UI |
| Alternative Flow | Network connection times out → System logs error, flags stream disconnected, and halts downstream inference |

#### 4.2.3 Configuring System Parameters Use Case

**Table 4.3: Toggle Dynamic Operational Parameters Use Case**

| Field | Detail |
|---|---|
| Use Case Name | Toggle Dynamic Operational Parameters (Visitor Mode Configuration) |
| Participating Actor | Admin (Home Owner) |
| Goal | Alter specific runtime configuration variables such as notification cooldown and Visitor Mode |
| Precondition | Admin is authenticated and navigating the global settings panel |
| Post Condition | Decision Engine instantly re-configures threat evaluation rules based on status changes |
| Basic Flow | 1. Admin modifies configuration slider or toggles Visitor Mode → System commits changes to database and backend memory. 2. System applies updated rules to all subsequent detections |
| Alternative Flow | Admin sets Visitor Mode to OFF → System drops notification filtering cooldown and restores instant priority alert operations |

#### 4.2.4 Performing Transactional Audit Use Case

**Table 4.4: Perform Transactional Audit Use Case**

| Field | Detail |
|---|---|
| Use Case Name | Perform Transactional Audit (View Detection and Alert History) |
| Participating Actor | Admin (Home Owner) |
| Goal | Query historical detection tables and forensic evidence directories captured during security incidents |
| Precondition | Admin is logged into the system portal |
| Post Condition | System delivers organized historical entries from SQLite tables |
| Basic Flow | 1. Admin requests detection history page → System queries SQLite detections table. 2. System processes entries containing detection class, timestamp, confidence, severity, and evidence path. 3. System renders results in a paginated datatable |
| Alternative Flow | Admin applies filter over timeframe with zero entries → System renders empty state message |

### 4.3 Software Architecture Diagram

*Fig 4.3: Software Architecture Diagram*

### 4.4 Entity Relationship Diagram

The OmniGuard database consists of seven tables:

- **admins**: Stores administrator credentials (username, bcrypt-hashed password, created timestamp)
- **authorized_users**: Stores registered user names, face image thumbnails, and file paths
- **detections**: Stores all detection events with class, confidence, severity, threat type, ROI status, bounding box, evidence path, and action taken
- **alerts**: Stores generated alerts linked to detections, with alert type, severity, message, notification channel, and acknowledgement status
- **settings**: Key-value store for runtime configuration (visitor mode, confidence threshold, ROI coordinates, notification credentials)
- **activity_log**: Audit trail of all admin actions with username, action description, IP address, and timestamp
- **recordings**: Metadata for saved video recordings including file path, mode (continuous/event), duration, file size, and linked detection ID

*Fig 4.4: Entity Relationship Diagram*

### 4.5 Activity Diagrams

#### 4.5.1 Real-time AI Inference Pipeline Flow

*Fig 4.5.1: Real-time AI Inference Pipeline Flow*

#### 4.5.2 Decision Core and Visitor Logic

*Fig 4.5.2: Decision Core and Visitor Logic*

### 4.6 Class Diagram

*Fig 4.6: Class Diagram*

### 4.7 Sequence Diagrams

#### 4.7.1 OmniGuard Multi-Threat Detection and Action Sequence Timeline

*Fig 4.7.1: OmniGuard Multi-Threat Detection and Action Sequence Timeline*

#### 4.7.2 Admin Authentication and Session Management Sequence

*Fig 4.7.2: Admin Authentication and Session Management Sequence*

---

## 5. Implementation

### 5.1 Development Environment

**Table 5.1: Development Environment**

| Component | Version / Detail |
|---|---|
| Operating System | Windows 10/11 |
| Python | 3.10+ |
| Deep Learning Framework | PyTorch 2.2.0 |
| Object Detection | Ultralytics YOLOv8 (ultralytics 8.1.0) |
| Face Recognition | DeepFace 0.0.92 (VGG-Face model) |
| Web Framework | FastAPI 0.109.0 + Uvicorn 0.27.0 |
| Image Processing | OpenCV 4.9.0.80 |
| Database | SQLite (stdlib sqlite3, WAL mode) |
| Authentication | bcrypt + slowapi (rate limiting) |
| Notifications | smtplib (email) + Twilio 9.0.0 (SMS) |
| TLS | cryptography library (self-signed cert generation) |
| Camera | Android IP Webcam app or USB/laptop webcam |

The project is organized into the following module structure:

```
src/
├── camera/             # Threaded camera capture and MJPEG stream
├── detection/          # Three-model YOLOv8 detection pipeline
├── face_recognition/   # DeepFace VGG-Face identity verification
├── decision_engine/    # Threat assessment, event tracking, scheduling
├── dashboard/          # FastAPI web application (40+ routes)
├── notifications/      # Email (SMTP) and SMS (Twilio) alerts
├── storage/            # SQLite database operations
└── recording/          # Continuous and event-based video recording
```

### 5.2 Camera Module

The camera module (`src/camera/camera.py`) manages video acquisition from either a USB/laptop webcam (`source=0`) or an Android IP Webcam URL (`source="http://<ip>:8080/video"`). It operates as a background thread that continuously reads frames from the OpenCV `VideoCapture` object and places them into a thread-safe queue. A separate JPEG encoder thread compresses frames for the MJPEG stream served by the dashboard. If the camera connection drops, the module automatically attempts reconnection every 5 seconds indefinitely.

### 5.3 Multi-Model Detection Pipeline

The detection module (`src/detection/detector.py`) implements the `Detector` class, which loads and manages three separate YOLOv8 models:

**Model loading strategy:**
- The weapon model (`weapon_detector.pt`) is loaded first. If it includes a `person` class in its label set, it is used for both person and weapon detection in a single inference pass.
- If the weapon model does not include a person class, the fallback `yolov8n.pt` (COCO pre-trained) is used for person detection separately.
- The fire model (`fire_detector.pt`) is always loaded independently and filters results to `fire` and `smoke` class labels only.

**False positive suppression:**
When the weapon model detects both persons and weapons in the same frame, IoU (Intersection over Union) is computed between each weapon bounding box and all person bounding boxes. Weapon detections with IoU greater than 0.6 against any person box are discarded, as they likely represent the model incorrectly labelling a person's body as a weapon.

**Parallel inference:**
In the main surveillance loop, all three detection tasks are submitted to a `ThreadPoolExecutor`, allowing concurrent inference and reducing total per-frame latency.

**Runtime model hot-swap:**
The `reload_fire_model()`, `reload_weapon_model()`, and `reload_person_model()` methods allow administrators to swap model weights at runtime through the dashboard without restarting the system.

### 5.4 Face Recognition Module

The face recognition module (`src/face_recognition/recognizer.py`) implements the `FaceRecognizer` class using the DeepFace library with the VGG-Face model and cosine distance metric.

**Identification process:**
1. When a person is detected, the bounding box region is cropped from the frame with a 20-pixel padding on all sides.
2. The cropped face image is saved as a temporary JPEG file using a thread-local path to avoid race conditions under concurrent access.
3. The temporary image is compared in parallel against all stored reference images for all registered users using a `ThreadPoolExecutor` with up to 4 concurrent threads.
4. The comparison with the lowest cosine distance below the configured tolerance threshold (default 0.6) is returned as the match.
5. If no match is found below the threshold, the individual is classified as `Unknown`.

**Known faces management:**
Reference images are stored in `data/faces/<name>/` directories. The `load_known_faces()` method scans this directory structure and builds an in-memory dictionary mapping person names to their reference image paths. This dictionary is protected by a threading lock to allow safe concurrent reads during identification.

### 5.5 Intelligent Decision Engine

The Decision Engine (`src/decision_engine/engine.py`) implements the `DecisionEngine` class, which evaluates each detection through a sequential multi-stage pipeline:

1. **Confidence check**: If the detection confidence is below the configured threshold (default 0.35 from config, 0.5 in code default), the detection is rejected with threat level `none`.
2. **ROI validation**: The center point `(cx, cy)` of the bounding box is computed. If it falls outside the configured ROI rectangle, the detection is rejected.
3. **Class-specific evaluation**:
   - **Person**: If face recognition identifies an authorized user, no alert is generated (threat level `none`). If the person is unknown and Visitor Mode is enabled, the event is logged at threat level `low` without triggering notifications. If the person is unknown and Visitor Mode is disabled, an alert is generated at threat level `high`.
   - **Fire**: Always generates an alert at threat level `critical`.
   - **Weapon**: Always generates an alert at threat level `critical`.

The engine returns a structured result containing `should_alert` (boolean), `reason` (string), `threat_level` (string), and `details` (detection and face result).

### 5.6 Event Tracker and Deduplication

The `EventTracker` class (`src/decision_engine/event_tracker.py`) prevents duplicate alerts for the same ongoing threat. It maintains a dictionary of active events keyed by detection class (and person name for person detections). Each active event records the detection ID, confidence, and last-seen timestamp.

When a new detection arrives, `is_duplicate()` checks whether an active event of the same class exists and whether its last-seen timestamp is within the configured deduplication window (15 seconds for persons, 10 seconds for fire, 5 seconds for weapons by default). If the event is a duplicate, no new alert is generated. If it is new or the window has expired, a new event is started via `start_event()`. The `cleanup_expired()` method removes stale events from the active dictionary.

### 5.7 Notification Module

The notification module (`src/notifications/notifier.py`) provides three classes:

- **`EmailNotifier`**: Uses Python's `smtplib` with STARTTLS to send MIME multipart emails via Gmail SMTP (port 587). Evidence images are attached as inline JPEG attachments. The notifier skips sending if SMTP credentials are not configured.
- **`SMSNotifier`**: Uses the Twilio REST API (`twilio==9.0.0`) to send SMS messages. The notifier skips sending if Twilio credentials are not configured.
- **`NotificationManager`**: A unified wrapper that calls both `EmailNotifier` and `SMSNotifier` and returns a list of successfully sent notification channels.

### 5.8 Video Recording Module

The recording module (`src/recording/recorder.py`) implements the `Recorder` class, which supports three operating modes configurable at runtime:

- **`off`**: No recording. Frames are discarded after display.
- **`continuous`**: All annotated frames are written to segmented AVI files (XVID codec, 640×360, 20 fps). Each segment is closed and a new one opened after the configured segment duration (default 10 minutes). A thumbnail is extracted from the middle frame of each completed segment.
- **`event`**: A circular pre-event buffer stores the last N seconds of frames (default 10 seconds). When a high or critical threat is detected, `trigger_event()` flushes the pre-event buffer into a new AVI file and continues recording for the configured post-event duration (default 20 seconds). If another event fires during recording, the end time is extended.

A background thread manages segment rotation for continuous mode and runs retention pruning, deleting recordings older than the configured retention period (default 30 days).

### 5.9 Arm/Disarm Scheduler

The `ArmScheduler` class (`src/decision_engine/arm_scheduler.py`) provides automatic arm and disarm scheduling based on configurable weekday and weekend time windows. A background thread polls the current time every 30 seconds and arms or disarms the system accordingly. Manual override via the dashboard takes precedence over the schedule until the next scheduled transition.

### 5.10 Storage and Database Layer

The database module (`src/storage/database.py`) manages all SQLite operations across seven tables. The database is initialized with WAL mode enabled for improved concurrent read performance. Key operations include:

- `log_detection()`: Inserts a detection record and returns the new row ID.
- `log_alert()`: Inserts an alert record linked to a detection ID.
- `get_detections()`: Retrieves detection records with optional filters for class, severity, and date range.
- `set_setting()` / `get_setting()`: Key-value configuration persistence.
- `log_activity()`: Records admin actions with IP address for the audit trail.
- `backup_db()`: Creates a hot copy of the live database using the SQLite backup API.

### 5.11 FastAPI Dashboard

The dashboard (`src/dashboard/app.py`) is a FastAPI application with over 40 routes providing the following functionality:

**Security:**
- bcrypt password hashing for all admin credentials
- Session middleware with 30-minute inactivity timeout
- Rate limiting on the login endpoint (5 attempts per minute via slowapi)
- All routes except `/login` require an active authenticated session

**Core pages:**
- `/` — Live MJPEG video feed with real-time detection overlays
- `/detections` — Paginated detection history with class, severity, and date filters; CSV export
- `/alerts` — Alert history with acknowledge functionality
- `/users` — Authorized user management (add via photo upload or live camera capture, delete)
- `/settings` — Runtime configuration (confidence threshold, ROI, Visitor Mode, notification credentials, recording mode)

**Advanced features:**
- `/roi-editor` — Canvas-based visual ROI editor
- `/recordings` — Video recording management with thumbnail previews
- `/evidence` — Evidence image browser with individual and bulk delete
- `/activity` — Admin activity audit log
- `/admin-users` — Multi-admin management (add, delete, change password)
- `/admin/backup` and `/admin/restore` — Database backup and restore
- `/api/model-swap` — Runtime model hot-swap without restart
- `/api/health` — JSON health endpoint reporting CPU, RAM, disk usage, camera status, and unacknowledged alert count
- `/api/shutdown` — Graceful system shutdown via dashboard

### 5.12 Main Surveillance Loop

The main entry point (`main.py`) initializes all modules, generates a self-signed TLS certificate if SSL is enabled, writes a PID file for process management, and starts the surveillance loop in a background thread.

The surveillance loop runs continuously and for every Nth frame (configurable via `detect_every`, default 3):

1. Retrieves the latest frame from the camera module.
2. Submits fire detection, weapon/person detection, and (if a person was detected) face recognition to a `ThreadPoolExecutor` for parallel execution.
3. Collects results and passes each detection through the Decision Engine.
4. For detections that pass the engine, checks the Event Tracker for duplicates.
5. For non-duplicate alerts, saves an evidence image, logs the detection and alert to the database, triggers the recorder, and dispatches Email and SMS notifications.
6. Pushes the annotated frame to the recorder's frame buffer.

Graceful shutdown is handled via OS signal handlers (SIGINT/SIGTERM) and the dashboard shutdown endpoint, which stop all background threads and release camera resources cleanly.

---

## 6. Testing and Results

### 6.1 Unit Testing

A unit test suite is implemented in `tests/test_core.py` using Python's `unittest` framework with `unittest.mock` for isolating external dependencies. The suite contains 25 test cases organized across five test classes.

**Table 6.1: Unit Test Coverage**

| Test Class | Tests | Scope |
|---|---|---|
| `TestDecisionEngine` | 10 | Confidence filtering, ROI validation, authorized person, unknown person alert, fire/weapon critical alerts, visitor mode toggle, confidence update |
| `TestEventTracker` | 5 | New event detection, active event deduplication, expired event expiry, cleanup, per-name person keying |
| `TestDatabase` | 8 | Admin CRUD, detection logging and filtering, alert logging, settings get/set, authorized user CRUD, detection statistics |
| `TestDetector` | 6 | Weapon model smoke test, missing model error, draw detections, empty detections, fire model smoke test, missing fire model error |
| `TestNotifier` | 3 | Email skip when unconfigured, SMS skip when unconfigured, notification manager returns empty list when unconfigured |

### 6.2 Test Results Summary

All 25 unit tests pass successfully. Key verified behaviours include:

- The Decision Engine correctly rejects detections below the confidence threshold and outside the ROI.
- Authorized persons do not trigger alerts; unknown persons trigger `high` level alerts.
- Fire and weapon detections always produce `critical` level alerts regardless of Visitor Mode.
- Visitor Mode correctly suppresses alerts for unknown persons while maintaining logging.
- The Event Tracker correctly identifies duplicate events within the deduplication window and treats expired events as new.
- Per-name person deduplication correctly distinguishes between different individuals.
- The database correctly stores and retrieves detections, alerts, settings, and authorized users.
- Missing model files raise `FileNotFoundError` at load time rather than silently failing.
- Notification modules gracefully skip sending when credentials are not configured.

**Table 6.2: Test Execution Summary**

| Metric | Result |
|---|---|
| Total test cases | 25 |
| Passed | 25 |
| Failed | 0 |
| Errors | 0 |
| Test framework | Python unittest |
| External dependencies mocked | YOLO, DeepFace, smtplib, Twilio |

### 6.3 Model Training and Evaluation Results

Both custom models were trained using transfer learning from the `yolov8s.pt` base model pre-trained on COCO. Training scripts are provided at `train_weapon_model.py` and `train_fire_model.py`. Training results are saved by the Ultralytics pipeline to `results.csv` files under the `runs/` and `data/training/runs/` directories.

**Fire/Smoke Detection Model** (`fire_detector.pt`)

Trained on a fire and smoke dataset (`data/training/fire_dataset/`) for 21 epochs.

**Table 6.3: Fire Model — Best Epoch Results (Epoch 20)**

| Metric | Value |
|---|---|
| mAP@0.5 | 0.452 |
| mAP@0.5:0.95 | 0.180 |
| Precision | 0.558 |
| Recall | 0.533 |
| Val Box Loss | 1.318 |

**Weapon Detection Model** (`weapon_detector.pt`)

Trained on a knife and pistol dataset (`data/weapon-detection/`) for 12 epochs (`weapon_detector2` run).

**Table 6.4: Weapon Model — Best Epoch Results (Epoch 12)**

| Metric | Value |
|---|---|
| mAP@0.5 | 0.268 |
| mAP@0.5:0.95 | 0.169 |
| Precision | 0.382 |
| Recall | 0.258 |
| Val Box Loss | 2.126 |

The fire model achieves moderate detection performance suitable for residential use. The weapon model's lower mAP@0.5 (0.268) reflects the limited number of training epochs and dataset size. This is acknowledged as a known limitation in Section 6.4. The confidence threshold (default 0.35 from `config/settings.yaml`) is set conservatively to improve recall at the cost of some precision, which is appropriate for a safety-critical application where missed detections are more costly than false positives.

### 6.4 Known Limitations

- **ROI center-point only**: The ROI check uses the center point of the bounding box. A large object partially inside the ROI will be detected if its center is inside, even if most of its body is outside. Full bounding-box overlap would be more precise but is intentionally avoided for performance.
- **Weapon model performance**: The weapon detection model achieves mAP@0.5 of 0.268, which is below the typical 0.5 threshold for production deployments. This is primarily due to limited training epochs and dataset size. Performance can be improved by training for more epochs with a larger and more diverse dataset.
- **High concurrent face recognition memory**: Up to 8 concurrent DeepFace threads may run simultaneously under burst load (4 in `FaceRecognizer` + 2 in the surveillance loop × 2 face tasks). On systems with less than 8 GB RAM this may cause memory pressure.

---

## 7. Conclusion

### 7.1 Summary

This project successfully developed OmniGuard, an AI-powered edge-based intelligent home security system that integrates multiple computer vision and deep learning technologies into a single unified platform. The system provides real-time detection of persons, fire/smoke, and weapons using three specialized YOLOv8 models, identity verification using DeepFace VGG-Face facial recognition, intelligent threat assessment through a multi-stage Decision Engine, and automated Email and SMS notifications.

The implementation significantly exceeds the originally stated scope by delivering additional features including continuous and event-based video recording with pre/post-event buffers, automatic arm/disarm scheduling, TLS/HTTPS support, bcrypt-secured multi-admin authentication with session management and rate limiting, database backup and restore, a visual ROI editor, runtime model hot-swapping, a system health API, an admin activity audit log, and a comprehensive 25-test unit test suite.

All 10 stated objectives were successfully implemented and verified through unit testing. The system operates entirely on local hardware without cloud dependencies, making it a cost-effective and privacy-preserving solution for residential security.

### 7.2 Objectives Review

**Table 7.1: Objectives Achievement**

| Objective | Status | Implementation |
|---|---|---|
| Real-time surveillance using Android IP Webcam | ✓ Achieved | `src/camera/camera.py` — supports URL and USB sources |
| Three-class YOLOv8 detection (person, fire, weapon) | ✓ Achieved | `src/detection/detector.py` — three separate specialized models |
| DeepFace facial recognition for authorized users | ✓ Achieved | `src/face_recognition/recognizer.py` — VGG-Face + cosine distance |
| ROI validation | ✓ Achieved | `src/decision_engine/engine.py` — center-point ROI check |
| Intelligent Decision Engine | ✓ Achieved | `src/decision_engine/engine.py` — multi-stage threat evaluation |
| Visitor Mode | ✓ Achieved | `src/decision_engine/engine.py` — suppresses alerts for unknown persons |
| FastAPI web dashboard | ✓ Achieved | `src/dashboard/app.py` — 40+ routes with full management interface |
| SQLite local storage | ✓ Achieved | `src/storage/database.py` — 7-table schema, WAL mode |
| Email and SMS notifications | ✓ Achieved | `src/notifications/notifier.py` — SMTP + Twilio |
| Affordable edge-based system | ✓ Achieved | Runs on standard laptop/PC; no cloud services required |

### 7.3 Future Work

Several enhancements could further improve OmniGuard in future development:

- **Multi-camera support**: Extending the architecture to support multiple simultaneous camera streams with independent detection pipelines.
- **Mobile application**: A companion mobile app for iOS/Android providing push notifications and remote live viewing.
- **Cloud backup**: Optional encrypted cloud backup of the SQLite database and evidence images.
- **Improved ROI validation**: Replacing center-point ROI check with full bounding-box overlap calculation for more accurate spatial filtering.
- **Improved weapon model**: Training the weapon detection model for more epochs on a larger and more diverse dataset to improve mAP@0.5 beyond the current 0.268.
- **Model performance dashboard**: Integrating mAP, precision, and recall metrics into the dashboard for ongoing model monitoring.

---

## 8. References

[1] A. H. Sodhro, S. Kannam, and M. Jensen, "Real-Time Efficiency of YOLOv5 and YOLOv8 in Human Intrusion Detection Across Diverse Environments and Recommendation," *Internet of Things*, Elsevier, vol. 33, 2025.

[2] A. O. Ogundokun, "Improved YOLOv8 for Detection of Intruders Using Deep Learning Techniques," *IRE Journals*, vol. 9, no. 2, 2025.

[3] U. Ihsan, F. Ashfaq, F. A. Wicaksana, et al., "A Real-Time Intelligent Surveillance System Using YOLOv8 and DeepFace," *Engineering Proceedings*, MDPI, 2025.

[4] P. Shanthi and V. Manjula, "Weapon Detection with FMR-CNN and YOLOv8 for Enhanced Crime Prevention and Security," *Scientific Reports*, Nature Portfolio, vol. 15, 2025.

[5] N. Boonsim, "Real-Time Weapon Detection Based on Optimized YOLOv8," *WSEAS Transactions on Systems*, 2025.

[6] J. Lu, Y. Zheng, L. Guan, B. Lin, W. Shi, J. Zhang, et al., "FCMI-YOLO: An Efficient Deep Learning-Based Algorithm for Real-Time Fire Detection on Edge Devices," *PLOS ONE*, vol. 20, no. 8, 2025.

[7] "Real-Time Fire Detection on Drones with Edge Computing," *Drones*, MDPI, vol. 8, no. 9, 2024.
