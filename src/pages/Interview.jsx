import React, { useEffect, useRef, useState } from "react";
import * as tf from "@tensorflow/tfjs";
import * as faceLandmarksDetection from "@tensorflow-models/face-landmarks-detection";
import * as cocoSsd from "@tensorflow-models/coco-ssd";
import "@tensorflow/tfjs-backend-webgl";
import "../../index.css"; // your styling

const Interview = ({ candidateId = "test123" }) => {
  const videoRef = useRef(null);
  const canvasRef = useRef(null);
  const faceDetectorRef = useRef(null);
  const objectDetectorRef = useRef(null);
  const mediaRecorderRef = useRef(null);
  const recordedChunksRef = useRef([]);

  const [activity, setActivity] = useState("Loading detectors...");
  const [recording, setRecording] = useState(false);
  const [videoUrl, setVideoUrl] = useState("");
  const [logs, setLogs] = useState([]);

  const faceMissingTimeRef = useRef(null);
  const detectionActiveRef = useRef(true);

  // Load TF backend & detectors
  useEffect(() => {
    const loadDetectors = async () => {
      await tf.setBackend("webgl"); 
      await tf.ready();

      const faceDetector = await faceLandmarksDetection.createDetector(
        faceLandmarksDetection.SupportedModels.MediaPipeFaceMesh,
        { runtime: "tfjs", refineLandmarks: true }
      );
      const objectDetector = await cocoSsd.load();
      faceDetectorRef.current = faceDetector;
      objectDetectorRef.current = objectDetector;
      setActivity("Detectors loaded. Waiting for face...");
      logLocal("detectors_loaded");
    };
    loadDetectors();
  }, []);

  // Setup camera & MediaRecorder
  useEffect(() => {
    const setupCamera = async () => {
      const stream = await navigator.mediaDevices.getUserMedia({
        video: { width: 640, height: 480 },
        audio: true,
      });
      videoRef.current.srcObject = stream;

      const mime = "video/webm; codecs=vp8";
      mediaRecorderRef.current = new MediaRecorder(stream, { mimeType: mime });
      mediaRecorderRef.current.ondataavailable = (e) => {
        if (e.data.size > 0) recordedChunksRef.current.push(e.data);
      };
      mediaRecorderRef.current.onstop = () => {
        const blob = new Blob(recordedChunksRef.current, { type: mime });
        recordedChunksRef.current = [];
        const reader = new FileReader();
        reader.onload = () => setVideoUrl(reader.result);
        reader.readAsDataURL(blob);
      };

      await new Promise((resolve) => {
        videoRef.current.onloadedmetadata = () => {
          videoRef.current.play();
          canvasRef.current.width = videoRef.current.videoWidth;
          canvasRef.current.height = videoRef.current.videoHeight;
          resolve();
        };
      });
    };
    setupCamera();
  }, []);

  // Local activity log
  const logLocal = (type, meta = {}) => {
    const entry = { type, timestamp: new Date().toLocaleTimeString(), meta };
    setLogs((prev) => [...prev, entry]);
    console.log("Activity log:", entry);
  };

  // Face direction detection
  const getFaceDirection = (keypoints) => {
    if (!keypoints || keypoints.length < 455) return "Unknown";
    const nose = keypoints[1],
      leftCheek = keypoints[234],
      rightCheek = keypoints[454],
      forehead = keypoints[10];
    const dx = rightCheek.x - leftCheek.x;
    const offsetX = nose.x - (leftCheek.x + dx / 2);
    let horizontal = offsetX > 15 ? "Looking Right" : offsetX < -15 ? "Looking Left" : "Forward";
    const dy = forehead.y - nose.y;
    const vertical = dy > 10 ? "Tilting Down" : dy < -10 ? "Tilting Up" : "";
    return vertical ? `${horizontal} & ${vertical}` : horizontal;
  };

  // Detection loop
  const startDetection = () => {
    detectionActiveRef.current = true;
    const ctx = canvasRef.current.getContext("2d");

    const loop = async () => {
      if (!detectionActiveRef.current) return;

      try {
        const faces = await faceDetectorRef.current.estimateFaces(videoRef.current);
        const objects = await objectDetectorRef.current.detect(videoRef.current);

        ctx.clearRect(0, 0, canvasRef.current.width, canvasRef.current.height);
        ctx.drawImage(videoRef.current, 0, 0, canvasRef.current.width, canvasRef.current.height);

        // Face detection rules
        if (faces.length === 0) {
          if (!faceMissingTimeRef.current) faceMissingTimeRef.current = Date.now();
          const elapsed = (Date.now() - faceMissingTimeRef.current) / 1000;
          setActivity(`Face missing (${Math.floor(elapsed)}s)`);
          if (elapsed > 10) {
            setActivity("Aborted: No face detected for 10s");
            detectionActiveRef.current = false;
            logLocal("abort_no_face");
          }
        } else if (faces.length > 1) {
          setActivity("Aborted: Multiple faces detected");
          detectionActiveRef.current = false;
          logLocal("abort_multiple_faces");
        } else {
          faceMissingTimeRef.current = null;
          faces[0].keypoints.forEach((p) => {
            ctx.fillStyle = "red";
            ctx.beginPath();
            ctx.arc(p.x, p.y, 1.5, 0, 2 * Math.PI);
            ctx.fill();
          });
          const dir = getFaceDirection(faces[0].keypoints);
          setActivity(dir);
          if (dir.includes("Looking")) logLocal("lost_focus", { direction: dir });
        }

        // Phone detection
        objects.forEach((o) => {
          if (o.class === "cell phone") {
            logLocal("unauthorized_item", { object: "phone" });
            ctx.strokeStyle = "orange";
            ctx.lineWidth = 3;
            ctx.strokeRect(o.bbox[0], o.bbox[1], o.bbox[2], o.bbox[3]);
            ctx.font = "16px Arial";
            ctx.fillStyle = "orange";
            ctx.fillText("Phone", o.bbox[0], o.bbox[1] > 20 ? o.bbox[1] - 5 : o.bbox[1] + 15);
          }
        });
      } catch (err) {
        console.error("Detection error:", err);
      }

      requestAnimationFrame(loop);
    };

    loop();
  };

  const startInterview = () => {
    recordedChunksRef.current = [];
    mediaRecorderRef.current.start();
    setRecording(true);
    logLocal("start_interview");
    startDetection();
  };

  const stopInterview = () => {
    mediaRecorderRef.current.stop();
    setRecording(false);
    detectionActiveRef.current = false;
    logLocal("end_interview");
  };

  return (
    <div className="dashboard">
      <h2>Interview: {candidateId}</h2>
      <div className="video-container">
        <video ref={videoRef} autoPlay muted playsInline />
        <canvas ref={canvasRef} className="overlay" />
      </div>

      <div className="controls">
        {!recording ? (
          <button onClick={startInterview}>Start Interview</button>
        ) : (
          <button onClick={stopInterview}>Stop Interview</button>
        )}
      </div>

      <div className="activity">
        <strong>Activity:</strong> {activity}
      </div>

      {videoUrl && (
        <div className="recorded-video">
          <h3>Recorded Video:</h3>
          <video src={videoUrl} controls />
          <a href={videoUrl} download={`interview_${candidateId}.webm`}>Download Video</a>
        </div>
      )}

      {logs.length > 0 && (
        <div className="logs">
          <h3>Activity Logs:</h3>
          <ul>
            {logs.map((log, i) => (
              <li key={i}>
                [{log.timestamp}] {log.type} {log.meta.direction ? `- ${log.meta.direction}` : ""}{" "}
                {log.meta.object ? `- ${log.meta.object}` : ""}
              </li>
            ))}
          </ul>
        </div>
      )}
    </div>
  );
};

export default Interview;
