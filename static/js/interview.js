// static/js/interview.js
// NeuroLens - Interview page logic
// Expects backend endpoints:
// GET  /interview/start            -> { text, audio }
// POST /interview/answer           -> FormData(audio, question) -> { transcript, score, feedback[], next_question, next_audio, done }
// POST /download_interview_pdf     -> { qa: [...] } -> returns PDF bytes

(() => {
    // DOM
    const modeModal = document.getElementById('mode-modal');
    const timedBtn = document.getElementById('timed-btn');
    const untimedBtn = document.getElementById('untimed-btn');
  
    const questionBox = document.getElementById('question-box');
    const questionAudio = document.getElementById('question-audio');
    const timerDisplay = document.getElementById('timer-display');
  
    const cameraBox = document.getElementById('camera-box');
    const camVideo = document.getElementById('interview-cam');
    const recordIndicator = document.getElementById('record-indicator');
  
    const startBtn = document.getElementById('start-answer-btn');
    const stopBtn = document.getElementById('stop-answer-btn');
    const skipBtn = document.getElementById('next-q-skip');
  
    const aiLoader = document.getElementById('ai-loader');
    const feedbackBox = document.getElementById('feedback-box');
    const feedbackContent = document.getElementById('feedback-content');
  
    const summarySec = document.getElementById('interview-summary');
    const summaryContent = document.getElementById('summary-content');
    const downloadBtn = document.getElementById('download-report-btn');
  
    const endInterviewBtn = document.getElementById('end-interview-now');
  
    // sound fx
    const sfxStart = document.getElementById('sfx-start');
    const sfxStop = document.getElementById('sfx-stop');
    const sfxThinking = document.getElementById('sfx-thinking');
    const sfxNewQ = document.getElementById('sfx-newq');
  
    // state
    let isTimed = false;
    let perQuestionSec = 45;
    let timerInterval = null;
  
    let camStream = null;
    let micStream = null;
    let mediaRecorder = null;
    let audioChunks = [];
  
    let currentQuestion = '';
    let currentAudioUrl = '';
    const QA = []; // accumulate { question, transcript, score, feedback }
  
    // ---------- MODE CHOICE ----------
    timedBtn && timedBtn.addEventListener('click', () => {
      isTimed = true;
      modeModal.classList.add('hidden');
      bootInterview();
    });
    untimedBtn && untimedBtn.addEventListener('click', () => {
      isTimed = false;
      modeModal.classList.add('hidden');
      bootInterview();
    });
  
    // ---------- BOOT: request first question ----------
    async function bootInterview() {
      resetUIForNewInterview();
      try {
        showLoader("Preparing first question...");
        const res = await fetch('/interview/start');
        const j = await res.json();
        hideLoader();
  
        if (j.text) {
          setQuestion(j.text, j.audio || null);
        } else {
          setQuestion("Could not fetch question. Try again.");
        }
      } catch (e) {
        hideLoader();
        console.error(e);
        setQuestion("Network error fetching first question.");
      }
    }
  
    // ---------- SET QUESTION ----------
    function setQuestion(text, audioUrl=null) {
      currentQuestion = text;
      questionBox.textContent = text;
      if (audioUrl) {
        currentAudioUrl = audioUrl;
        questionAudio.src = audioUrl;
        questionAudio.style.display = 'block';
        // autoplay voice
        questionAudio.play().catch(()=>{ /* autoplay blocked */ });
      } else {
        questionAudio.style.display = 'none';
      }
      // play small new question fx
      try { sfxNewQ && sfxNewQ.play().catch(()=>{}); } catch(_) {}
      // Reset feedback area
      feedbackBox.classList.add('hidden');
      feedbackContent.innerHTML = '';
    }
  
    // ---------- CAMERA ----------
    async function openCamera() {
      try {
        camStream = await navigator.mediaDevices.getUserMedia({ video:true, audio:false });
        camVideo.srcObject = camStream;
        cameraBox.classList.remove('hidden');
      } catch (e) {
        console.warn("Camera denied or not available", e);
      }
    }
    function closeCamera() {
      if (camStream) camStream.getTracks().forEach(t=>t.stop());
      camVideo.srcObject = null;
      cameraBox.classList.add('hidden');
    }
  
    // ---------- AUDIO RECORDING ----------
    async function startRecording() {
      // start camera & mic
      await openCamera();
      try {
        micStream = await navigator.mediaDevices.getUserMedia({ audio: true, video:false });
      } catch (e) {
        console.warn("Mic permission error", e);
        micStream = null;
      }
  
      // prepare MediaRecorder for mic (if available)
      audioChunks = [];
      if (micStream) {
        try {
          mediaRecorder = new MediaRecorder(micStream, { mimeType: 'audio/webm' });
        } catch (e) {
          mediaRecorder = new MediaRecorder(micStream);
        }
        mediaRecorder.ondataavailable = ev => {
          if (ev.data && ev.data.size>0) audioChunks.push(ev.data);
        };
        mediaRecorder.onstop = async () => {
          // assemble audio
          const blob = new Blob(audioChunks, { type: 'audio/webm' });
          await submitAnswer(blob);
        };
        mediaRecorder.start();
      } else {
        // fallback: create silent blob after stop
        mediaRecorder = null;
        audioChunks = [];
      }
  
      // UI
      startBtn.classList.add('hidden');
      stopBtn.classList.remove('hidden');
      recordIndicator.classList.remove('hidden');
  
      // sound fx
      try { sfxStart && sfxStart.play().catch(()=>{}); } catch(_) {}
  
      // timer
      if (isTimed) startTimer(perQuestionSec);
    }
  
    function stopRecording() {
      if (mediaRecorder && mediaRecorder.state === 'recording') {
        mediaRecorder.stop();
      } else {
        // if no mic, still proceed with an empty blob
        const blob = new Blob([], { type: 'audio/webm' });
        submitAnswer(blob);
      }
  
      // UI
      stopBtn.classList.add('hidden');
      recordIndicator.classList.add('hidden');
      try { sfxStop && sfxStop.play().catch(()=>{}); } catch(_) {}
  
      stopTimer();
      if (micStream) micStream.getTracks().forEach(t=>t.stop());
    }
  
    // ---------- TIMER ----------
    function startTimer(seconds) {
      let t = seconds;
      timerDisplay.textContent = `⏱ ${t}s`;
      timerDisplay.classList.remove('hidden');
  
      timerInterval && clearInterval(timerInterval);
      timerInterval = setInterval(()=> {
        t--;
        timerDisplay.textContent = `⏱ ${t}s`;
        if (t<=0) {
          clearInterval(timerInterval);
          // auto stop
          stopRecording();
        }
      }, 1000);
    }
    function stopTimer() {
      timerInterval && clearInterval(timerInterval);
      timerDisplay.classList.add('hidden');
    }
  
    // ---------- SUBMIT ANSWER (send blob) ----------
    async function submitAnswer(audioBlob) {
      showLoader("AI analyzing your answer...");
      try {
        const fd = new FormData();
        fd.append('audio', audioBlob, 'answer.webm');
        fd.append('question', currentQuestion || '');
  
        const resp = await fetch('/interview/answer', { method: 'POST', body: fd });
        const j = await resp.json();
  
        // append to QA
        QA.push({
          question: currentQuestion,
          transcript: j.transcript || '',
          score: j.score || 0,
          feedback: j.feedback || []
        });
  
        // show feedback
        showFeedback(j);
  
        if (j.done) {
          // interview finished
          hideLoader();
          showSummary();
          return;
        }
  
        // next question - play new question audio and set UI
        setQuestion(j.next_question || 'Next question unavailable', j.next_audio || null);
  
        // small thinking sfx while generating next
        try { sfxThinking && sfxThinking.play().catch(()=>{}); } catch(_) {}
  
        hideLoader();
        // show start button for next answer
        startBtn.classList.remove('hidden');
        stopBtn.classList.add('hidden');
  
      } catch (err) {
        console.error("submitAnswer error", err);
        hideLoader();
        alert("Error submitting answer. See console.");
      } finally {
        stopTimer();
      }
    }
  
    // ---------- SHOW/HIDE LOADER & FEEDBACK ----------
    function showLoader(msg) {
      aiLoader.classList.remove('hidden');
      aiLoader.querySelector('p') && (aiLoader.querySelector('p').innerText = msg || 'Processing...');
    }
    function hideLoader() {
      aiLoader.classList.add('hidden');
    }
  
    function showFeedback(j) {
      feedbackBox.classList.remove('hidden');
      feedbackContent.innerHTML = `
        <p style="font-weight:700;margin:0 0 6px">Score: ${j.score ?? 'N/A'}</p>
        <div style="color:#374151">${(j.feedback || []).map(it => `<div style="margin:6px 0">• ${it}</div>`).join('')}</div>
        <p style="margin-top:10px;color:#6b7280;font-size:13px;"><b>Transcript:</b> ${(j.transcript||'').slice(0,700)}</p>
      `;
    }
  
    // ---------- SHOW SUMMARY + DOWNLOAD ----------
    function showSummary() {
      // hide live UI
      stopTimer();
      closeStreams();
  
      summaryContent.innerHTML = '';
      QA.forEach((q,i) => {
        const block = document.createElement('div');
        block.style.marginBottom = '12px';
        block.style.padding = '12px';
        block.style.borderRadius = '10px';
        block.style.background = '#FFFBF0';
        block.innerHTML = `<strong>Q${i+1}:</strong> ${q.question}
          <div style="margin-top:6px"><strong>Answer:</strong> ${q.transcript}</div>
          <div style="margin-top:6px"><strong>Score:</strong> ${q.score}</div>
          <div style="margin-top:6px"><strong>Feedback:</strong><div style="margin-left:10px">${q.feedback.map(f=>`<div>• ${f}</div>`).join('')}</div></div>`;
        summaryContent.appendChild(block);
      });
  
      summarySec.classList.remove('hidden');
      downloadBtn.classList.remove('hidden');
      feedbackBox.classList.add('hidden');
  
      // Play final newq sfx (optional)
      try { sfxNewQ && sfxNewQ.play().catch(()=>{}); } catch(_) {}
    }
  
    // ---------- DOWNLOAD REPORT ----------
    downloadBtn.addEventListener('click', async ()=>{
      try {
        downloadBtn.disabled = true;
        downloadBtn.innerText = 'Generating PDF...';
        const res = await fetch('/download_interview_pdf', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ qa: QA })
        });
        if (!res.ok) throw new Error('PDF generation failed');
        const blob = await res.blob();
        const url = URL.createObjectURL(blob);
        const a = document.createElement('a');
        a.href = url;
        a.download = 'NeuroLens_Interview_Report.pdf';
        document.body.appendChild(a);
        a.click();
        a.remove();
      } catch (e) {
        console.error(e);
        alert('Error generating PDF. Check server logs.');
      } finally {
        downloadBtn.disabled = false;
        downloadBtn.innerText = '📄 Download Report';
        // reset interview to start state after download
        resetUIForNewInterview();
      }
    });
  
    // ---------- SKIP QUESTION ----------
    skipBtn.addEventListener('click', ()=> {
      // immediately ask the backend for next question (simulate empty answer)
      submitAnswer(new Blob([], { type:'audio/webm' }));
    });
  
    // ---------- START/STOP BUTTONS ----------
    startBtn.addEventListener('click', () => startRecording());
    stopBtn.addEventListener('click', () => stopRecording());
    endInterviewBtn.addEventListener('click', () => {
      // finish immediately and show summary
      hideLoader();
      showSummary();
    });
  
    // ---------- HELPERS ----------
    function resetUIForNewInterview() {
      // clear state
      QA.length = 0;
      questionBox.textContent = 'Loading question...';
      questionAudio.src = '';
      questionAudio.style.display = 'none';
      summarySec.classList.add('hidden');
      downloadBtn.classList.add('hidden');
      feedbackBox.classList.add('hidden');
      feedbackContent.innerHTML = '';
      startBtn.classList.remove('hidden');
      stopBtn.classList.add('hidden');
      recordIndicator.classList.add('hidden');
      closeStreams();
      stopTimer();
    }
  
    function closeStreams() {
      try { if (camStream) camStream.getTracks().forEach(t=>t.stop()); } catch(_) {}
      try { if (micStream) micStream.getTracks().forEach(t=>t.stop()); } catch(_) {}
      camStream = null;
      micStream = null;
      cameraBox.classList.add('hidden');
      camVideo.srcObject = null;
    }
  
    // expose one small function if dev wants to bootstrap manually
    window.NeurolensBoot = bootInterview;
  
  })();
  