import React, { useEffect, useRef, useState } from "react";
import * as faceLandmarksDetection from "@tensorflow-models/face-landmarks-detection";
import * as cocoSsd from "@tensorflow-models/coco-ssd";
import "@tensorflow/tfjs-backend-webgl";
import "../index.css";

const Interview = ({ candidateId = "test123" }) => {
  const videoRef = useRef(null);
  const canvasRef = useRef(null);
  const faceDetectorRef = useRef(null);
  const objectDetectorRef = useRef(null);
  const mediaRecorderRef = useRef(null);

  const [activity, setActivity] = useState("Loading detectors...");
  const [recording, setRecording] = useState(false);
  const [videoUrl, setVideoUrl] = useState("");
  const [logs, setLogs] = useState([]);
  const [score, setScore] = useState(100);

  const faceMissingTimeRef = useRef(null);
  const detectionActiveRef = useRef(true);
  const recordedChunksRef = useRef([]);
  const penaltiesRef = useRef({ noFace: 0, multipleFaces: 0, lookingAway: 0, phone: 0 });
  const phoneDetectedRef = useRef(false);
  const lastDirectionRef = useRef("Forward");

  // Load detectors
  useEffect(() => {
    const loadDetectors = async () => {
      const faceDetector = await faceLandmarksDetection.createDetector(
        faceLandmarksDetection.SupportedModels.MediaPipeFaceMesh,
        {
          runtime: "tfjs",
          refineLandmarks: true,
          maxFaces: 5, // enable multiple face detection
        }
      );
      const objectDetector = await cocoSsd.load();
      faceDetectorRef.current = faceDetector;
      objectDetectorRef.current = objectDetector;
      setActivity("Detectors loaded. Waiting for face...");
      logLocal("detectors_loaded");
    };
    loadDetectors();
  }, []);

  // Setup camera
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

  const logLocal = (type, meta = {}) => {
    const entry = { type, timestamp: new Date().toLocaleTimeString(), meta };
    setLogs((prev) => [...prev, entry]);
  };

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

        // --- MULTIPLE FACE DETECTION ---
        if (faces.length === 0) {
          if (!faceMissingTimeRef.current) faceMissingTimeRef.current = Date.now();
          const elapsed = (Date.now() - faceMissingTimeRef.current) / 1000;
          setActivity(`Face missing (${Math.floor(elapsed)}s)`);
          if (elapsed > 10) {
            penaltiesRef.current.noFace += 10;
            stopInterview(); // abort
          }
        } else if (faces.length > 1) {
          setActivity("Multiple faces detected");
          penaltiesRef.current.multipleFaces += 20;
          stopInterview(); // abort
        } else {
          faceMissingTimeRef.current = null;

          // Draw face keypoints
          faces[0].keypoints.forEach((p) => {
            ctx.fillStyle = "red";
            ctx.beginPath();
            ctx.arc(p.x, p.y, 1.5, 0, 2 * Math.PI);
            ctx.fill();
          });

          // Head direction
          const dir = getFaceDirection(faces[0].keypoints);
          setActivity(dir);
          if (dir.includes("Looking Left") || dir.includes("Looking Right")) {
            penaltiesRef.current.lookingAway += 5;
            if (lastDirectionRef.current !== dir) logLocal("lost_focus", { direction: dir });
            lastDirectionRef.current = dir;
          } else lastDirectionRef.current = "Forward";
        }

        // --- PHONE DETECTION ---
        let phoneDetectedNow = false;
        objects.forEach((o) => {
          if (o.class === "cell phone") {
            phoneDetectedNow = true;
            ctx.strokeStyle = "orange";
            ctx.lineWidth = 3;
            ctx.strokeRect(o.bbox[0], o.bbox[1], o.bbox[2], o.bbox[3]);
            ctx.font = "16px Arial";
            ctx.fillStyle = "orange";
            ctx.fillText("Phone", o.bbox[0], o.bbox[1] > 20 ? o.bbox[1] - 5 : o.bbox[1] + 15);
          }
        });
        if (phoneDetectedNow && !phoneDetectedRef.current) {
          penaltiesRef.current.phone += 20;
          logLocal("unauthorized_item", { object: "phone" });
        }
        phoneDetectedRef.current = phoneDetectedNow;
      } catch (err) {
        console.error("Detection error:", err);
      }

      requestAnimationFrame(loop);
    };

    loop();
  };

  const computeScore = () => {
    let totalPenalty =
      penaltiesRef.current.noFace +
      penaltiesRef.current.multipleFaces +
      penaltiesRef.current.lookingAway +
      penaltiesRef.current.phone;
    let finalScore = 100 - totalPenalty;
    if (finalScore < 0) finalScore = 0;
    setScore(finalScore);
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
    computeScore();
  };

  return (
    <div className="dashboard">
      <h2>Interview: {candidateId}</h2>

      <div className="video-container">
        <video ref={videoRef} width={640} height={480} autoPlay muted playsInline />
        <canvas ref={canvasRef} width={640} height={480} className="overlay-canvas" />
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
          <video src={videoUrl} controls style={{ width: "480px" }} />
          <a href={videoUrl} download={`interview_${candidateId}.webm`}>
            Download Video
          </a>
        </div>
      )}

      {logs.length > 0 && (
        <div className="logs">
          <h3>Activity Logs:</h3>
          <ul>
            {logs.map((log, i) => (
              <li key={i}>
                [{log.timestamp}] {log.type}{" "}
                {log.meta.direction ? `- ${log.meta.direction}` : ""}{" "}
                {log.meta.object ? `- ${log.meta.object}` : ""}
              </li>
            ))}
          </ul>
        </div>
      )}

      {!recording && score !== 100 && (
        <div className="proctoring-report">
          <h3>Proctoring Report</h3>
          <p>
            <strong>Score:</strong> {score}/100
          </p>
          <ul>
            <li>No Face Penalty: {penaltiesRef.current.noFace}</li>
            <li>Multiple Faces Penalty: {penaltiesRef.current.multipleFaces}</li>
            <li>Looking Away Penalty: {penaltiesRef.current.lookingAway}</li>
            <li>Phone Detected Penalty: {penaltiesRef.current.phone}</li>
          </ul>
        </div>
      )}
    </div>
  );
};

export default Interview;
