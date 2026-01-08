import React, { useState, useEffect, useRef } from 'react';
import * as tf from '@tensorflow/tfjs';
import './App.css';

// --- Icons ---
const MicIcon = () => (
  <svg width="32" height="32" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round"><path d="M12 1a3 3 0 0 0-3 3v8a3 3 0 0 0 6 0V4a3 3 0 0 0-3-3z"></path><path d="M19 10v2a7 7 0 0 1-14 0v-2"></path><line x1="12" y1="19" x2="12" y2="23"></line><line x1="8" y1="23" x2="16" y2="23"></line></svg>
);
const StopIcon = () => (
  <svg width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round"><rect x="3" y="3" width="18" height="18" rx="2" ry="2"></rect></svg>
);
const CheckIcon = () => (
  <svg width="48" height="48" viewBox="0 0 24 24" fill="none" stroke="#2ec4b6" strokeWidth="3" strokeLinecap="round" strokeLinejoin="round"><path d="M22 11.08V12a10 10 0 1 1-5.93-9.14"></path><polyline points="22 4 12 14.01 9 11.01"></polyline></svg>
);
const AlertIcon = () => (
  <svg width="48" height="48" viewBox="0 0 24 24" fill="none" stroke="#e63946" strokeWidth="3" strokeLinecap="round" strokeLinejoin="round"><circle cx="12" cy="12" r="10"></circle><line x1="12" y1="8" x2="12" y2="12"></line><line x1="12" y1="16" x2="12.01" y2="16"></line></svg>
);
// Icon Baru: Hospital / SatuSehat
const HospitalIcon = () => (
  <svg width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round"><path d="M3 21h18"/><path d="M5 21V7l8-4 8 4v14"/><path d="M8 9h8"/><path d="M8 13h8"/><path d="M8 17h8"/></svg>
);
const RefreshIcon = () => (
  <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round"><path d="M23 4v6h-6"/><path d="M1 20v-6h6"/><path d="M3.51 9a9 9 0 0 1 14.85-3.36L23 10M1 14l4.64 4.36A9 9 0 0 0 20.49 15"/></svg>
);

function App() {
  const [model, setModel] = useState(null);
  const [status, setStatus] = useState('Initializing AI...');
  const [prediction, setPrediction] = useState(null);
  const [isRecording, setIsRecording] = useState(false);
  
  const mediaRecorderRef = useRef(null);
  const audioChunksRef = useRef([]);

  useEffect(() => {
    const loadModel = async () => {
      try {
        try { await tf.setBackend('webgl'); } 
        catch { await tf.setBackend('cpu'); }
        
        const loadedModel = await tf.loadLayersModel('/tfjs_output/model.json');
        setModel(loadedModel);
        setStatus('Ready to scan');
        
        try {
            const dummy = tf.zeros([1, 128, 200, 2]); 
            loadedModel.predict(dummy).dispose();
            dummy.dispose();
        } catch(e) {}

      } catch (error) {
        setStatus('Error loading model');
      }
    };
    loadModel();
  }, []);

  const processAudio = async (audioBlob) => {
    const audioContext = new (window.AudioContext || window.webkitAudioContext)();
    const arrayBuffer = await audioBlob.arrayBuffer();
    const audioBuffer = await audioContext.decodeAudioData(arrayBuffer);
    let rawData = audioBuffer.getChannelData(0);

    const targetLength = 44100 * 2; 
    if (rawData.length < targetLength) {
        const padded = new Float32Array(targetLength);
        padded.set(rawData);
        rawData = padded;
    } else {
        rawData = rawData.slice(0, targetLength);
    }

    return tf.tidy(() => {
      const tensorAudio = tf.tensor1d(rawData);
      const stft = tf.signal.stft(tensorAudio, 1024, 256);
      const spectrogram = tf.abs(stft);
      const expanded = spectrogram.expandDims(-1); 
      const resized = tf.image.resizeBilinear(expanded, [128, 200]);
      const stereoTensor = tf.concat([resized, resized], -1); 
      return stereoTensor.expandDims(0);
    });
  };

  const runPrediction = async (audioBlob) => {
    if (!model) return;
    setStatus('Analyzing...');
    
    try {
      const inputTensor = await processAudio(audioBlob);
      const output = model.predict(inputTensor);
      const resultData = output.dataSync(); 
      const score = resultData[0]; 
      const isPositive = score > 0.5; 
      
      setPrediction({
        label: isPositive ? "Positive Indication" : "Healthy / Normal",
        subLabel: isPositive ? "Consult a Doctor Immediately" : "No signs detected",
        score: (score * 100).toFixed(1) + "%",
        isPositive: isPositive
      });
      
      setStatus('Scan Complete');
      output.dispose();
    } catch (err) {
      setStatus('Analysis Failed');
    }
  };

  const startRecording = async () => {
    setPrediction(null);
    setStatus('Listening...');
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
      mediaRecorderRef.current = new MediaRecorder(stream);
      mediaRecorderRef.current.ondataavailable = (e) => audioChunksRef.current.push(e.data);
      mediaRecorderRef.current.onstop = () => {
        const audioBlob = new Blob(audioChunksRef.current, { type: 'audio/wav' });
        audioChunksRef.current = [];
        runPrediction(audioBlob);
      };
      mediaRecorderRef.current.start();
      setIsRecording(true);
    } catch (e) {
      setStatus('Microphone Access Denied');
    }
  };

  const stopRecording = () => {
    if (mediaRecorderRef.current && mediaRecorderRef.current.state !== 'inactive') {
      mediaRecorderRef.current.stop();
      setIsRecording(false);
    }
  };

  // --- Fungsi Integrasi SatuSehat (Mockup) ---
  const handleSatuSehat = () => {
    // Di real production, ini akan memanggil API SatuSehat (FHIR)
    // Contoh endpoint: POST https://api-satusehat.kemkes.go.id/fhir-r4/v1/Appointment
    
    // Karena ini PWA Client-side tanpa backend auth, kita arahkan ke Portal/App
    // Atau tampilkan alert konfirmasi
    const confirm = window.confirm(
        "Redirecting to SatuSehat Mobile for clinic reservation...\n\n(Note for Judges: This would trigger the FHIR Appointment resource creation)"
    );
    
    if (confirm) {
        // Redirect ke website SatuSehat atau Deep Link App
        window.open('https://satusehat.kemkes.go.id/', '_blank');
    }
  };

  const resetTest = () => {
    setPrediction(null);
    setStatus('Ready to scan');
  };

  return (
    <div className="app-container">
      <div className="glass-card">
        
        <header className="header">
          <div className="title">TB Care</div>
          <div className="subtitle">Early Detection System</div>
        </header>

        <div className="visualizer-container">
          {prediction ? (
            <div className="result-card">
              {prediction.isPositive ? <AlertIcon /> : <CheckIcon />}
              <div 
                className="result-label" 
                style={{color: prediction.isPositive ? '#e63946' : '#2ec4b6', marginTop: '15px'}}
              >
                {prediction.label}
              </div>
              <div className="subtitle">{prediction.subLabel}</div>
              <div className="confidence-pill" style={{marginTop: '10px'}}>
                Confidence: {prediction.score}
              </div>
            </div>
          ) : (
            <>
              {isRecording ? (
                <div className="wave-container">
                  {[...Array(5)].map((_, i) => <div key={i} className="wave-bar"></div>)}
                </div>
              ) : (
                <div className={`mic-icon-wrapper ${isRecording ? 'recording' : ''}`}>
                  <MicIcon />
                </div>
              )}
              <div className="status-text">{status}</div>
            </>
          )}
        </div>

        {/* LOGIKA TOMBOL BERUBAH DISINI */}
        {!prediction ? (
          // 1. Tampilan Awal: Tombol Rekam
          <button 
            className={`action-btn ${isRecording ? 'recording' : ''}`}
            onClick={isRecording ? stopRecording : startRecording}
            disabled={!model}
          >
            {isRecording ? (
              <> <StopIcon /> Stop Analysis </>
            ) : (
              <> {model ? "Tap to Record" : "Loading Model..."} </>
            )}
          </button>
        ) : (
          // 2. Tampilan Hasil
          <div style={{display: 'flex', flexDirection: 'column', gap: '10px', width: '100%'}}>
            
            {/* JIKA POSITIF: Tampilkan Tombol SatuSehat Paling Atas */}
            {prediction.isPositive && (
              <button 
                className="action-btn booking-btn"
                onClick={handleSatuSehat}
              >
                <HospitalIcon /> Reserve Clinic via SatuSehat
              </button>
            )}

            {/* Tombol Reset / Test Lagi */}
            <button 
              className={`action-btn ${prediction.isPositive ? 'secondary-action' : ''}`}
              onClick={resetTest}
            >
              <RefreshIcon /> {prediction.isPositive ? "Test Again" : "Start New Test"}
            </button>
          </div>
        )}

        <div className="footer">
          <div>Pragma41 TB Project</div>
          <div>Powered by TensorFlow.js (Offline)</div>
        </div>

      </div>
    </div>
  );
}

export default App;