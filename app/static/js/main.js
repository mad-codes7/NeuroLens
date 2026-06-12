// static/js/main.js
// Unified main JS for NeuroLens UI (light theme)

const scripts = [
    "Hello, my name is [Name]. I am a passionate problem solver with a background in Computer Engineering.",
    "My greatest strength is adaptability. In the fast-paced world of technology, I enjoy learning new frameworks.",
    "I handle stress by staying organized. When facing tight deadlines, I prioritize tasks.",
    "In five years, I see myself as a senior engineer leading impactful projects.",
];

let currType = 'image';
let mediaRecorder, chunks = [], stream;
let lastData = null;
let chart = null;

const scriptText = document.getElementById('script-text');
const newScriptBtn = document.getElementById('new-script-btn');
const modeUploadBtn = document.getElementById('mode-upload');
const modeLiveBtn = document.getElementById('mode-live');
const uploadControls = document.getElementById('upload-section');
const liveControls = document.getElementById('live-section');
const dragArea = document.getElementById('drag-drop-area');
const fileInput = document.getElementById('file-input');
const fileNameEl = document.getElementById('file-name');
const analyzeBtn = document.getElementById('analyze-btn');
const webcamPreview = document.getElementById('webcam-preview');
const startRecordBtn = document.getElementById('start-record-btn');
const stopRecordBtn = document.getElementById('stop-record-btn');
const recordingIndicator = document.getElementById('recording-indicator');
const downloadBtn = document.getElementById('download-btn');
const downloadStatus = document.getElementById('download-status');

if (scriptText) {
    scriptText.innerText = '"' + scripts[0] + '"';
}

// Mode toggle
function toggleMode(mode) {
    if (mode === 'upload') {
        if (modeUploadBtn) modeUploadBtn.className = "flex-1 py-3 rounded-lg text-sm font-bold text-primary bg-white shadow-sm transition-all";
        if (modeLiveBtn) modeLiveBtn.className = "flex-1 py-3 rounded-lg text-sm font-bold text-gray-500 hover:text-primary transition-all";
        if (uploadControls) uploadControls.classList.remove('hidden');
        if (liveControls) liveControls.classList.add('hidden');
        stopWebcam();
    } else {
        if (modeLiveBtn) modeLiveBtn.className = "flex-1 py-3 rounded-lg text-sm font-bold text-primary bg-white shadow-sm transition-all";
        if (modeUploadBtn) modeUploadBtn.className = "flex-1 py-3 rounded-lg text-sm font-bold text-gray-500 hover:text-primary transition-all";
        if (uploadControls) uploadControls.classList.add('hidden');
        if (liveControls) liveControls.classList.remove('hidden');
        startWebcam();
    }
    resetUI();
}

if (modeUploadBtn) modeUploadBtn.onclick = () => toggleMode('upload');
if (modeLiveBtn) modeLiveBtn.onclick = () => toggleMode('live');

// Drag/drop
if (dragArea && fileInput) {
    dragArea.onclick = () => fileInput.click();
    dragArea.ondragover = e => { e.preventDefault(); dragArea.classList.add('border-primary','bg-orange-100'); };
    dragArea.ondragleave = () => dragArea.classList.remove('border-primary','bg-orange-100');
    dragArea.ondrop = e => {
        e.preventDefault();
        dragArea.classList.remove('border-primary','bg-orange-100');
        if (e.dataTransfer.files.length) {
            fileInput.files = e.dataTransfer.files;
            handleFileSelect();
        }
    };
}

if (fileInput) fileInput.onchange = handleFileSelect;

function handleFileSelect() {
    if (!fileInput || !fileInput.files || !fileInput.files.length) return;
    const file = fileInput.files[0];

    // Infer type from radio OR file mime
    if (file && file.type) {
        if (file.type.startsWith('image/')) currType = 'image';
        else if (file.type.startsWith('video/')) currType = 'video';
    }

    fileNameEl && (fileNameEl.innerText = file.name || '');

    if (currType === 'image') {
        const reader = new FileReader();
        reader.onload = e => {
            const img = document.getElementById('image-preview-el');
            if (img) {
                img.src = e.target.result;
                img.classList.remove('hidden');
            }
        };
        reader.readAsDataURL(file);
    } else {
        const videoPlayer = document.getElementById('main-video-player');
        if (videoPlayer) {
            videoPlayer.src = URL.createObjectURL(file);
        }
        const img = document.getElementById('image-preview-el');
        img && img.classList.add('hidden');
    }
}

// Input type radio
document.querySelectorAll('input[name="type"]').forEach(r => r.onchange = e => {
    currType = e.target.value;
    if (fileInput) fileInput.value = '';
    if (fileNameEl) fileNameEl.innerText = '';
    const img = document.getElementById('image-preview-el');
    img && img.classList.add('hidden');
    if (fileInput) {
        if (currType === 'image') fileInput.setAttribute('accept', 'image/*');
        else fileInput.setAttribute('accept', 'video/*');
    }
});

// Live webcam
async function startWebcam() {
    try {
        if (!stream) {
            stream = await navigator.mediaDevices.getUserMedia({video: true, audio: true});
        }
        if (webcamPreview) {
            webcamPreview.srcObject = stream;
            try { await webcamPreview.play(); } catch (e) { /* autoplay may be blocked; that's ok */ }
        }
    } catch (e) {
        alert("Camera access required for live practice.");
    }
}
function stopWebcam() { if (stream) stream.getTracks().forEach(t => t.stop()); stream = null; }

// Change script button - calls /generate_script
if (newScriptBtn) {
    newScriptBtn.onclick = async () => {
        newScriptBtn.disabled = true;
        const oldText = newScriptBtn.innerText;
        newScriptBtn.innerText = 'Loading...';
        try {
            const res = await fetch('/generate_script');
            const j = await res.json();
            if (j && j.script) {
                scriptText && (scriptText.innerText = '"' + j.script + '"');
            } else {
                // fallback rotate local scripts
                scriptText && (scriptText.innerText = '"' + scripts[Math.floor(Math.random()*scripts.length)] + '"');
            }
        } catch (e) {
            scriptText && (scriptText.innerText = '"' + scripts[Math.floor(Math.random()*scripts.length)] + '"');
        } finally {
            newScriptBtn.disabled = false;
            newScriptBtn.innerText = oldText || 'Change Script ↻';
        }
    };
}

// Recording handlers
if (startRecordBtn) {
    startRecordBtn.onclick = async () => {
        // ensure webcam started
        if (!stream) {
            await startWebcam();
            if (!stream) { alert("Could not access camera."); return; }
        }

        chunks = [];
        try {
            mediaRecorder = new MediaRecorder(stream, {mimeType: 'video/webm;codecs=vp8,opus'});
        } catch (e) {
            try { mediaRecorder = new MediaRecorder(stream); } catch (e2) { alert("MediaRecorder not supported."); return; }
        }
        mediaRecorder.ondataavailable = e => { if (e.data && e.data.size > 0) chunks.push(e.data); };
        mediaRecorder.onstop = () => {
            const blob = new Blob(chunks, {type: 'video/webm'});
            const file = new File([blob], "recording.webm", {type: 'video/webm'});
            const vp = document.getElementById('main-video-player');
            if (vp) vp.src = URL.createObjectURL(blob);
            currType = 'video';
            uploadFile(file);
        };
        mediaRecorder.start(1000);
        startRecordBtn.classList.add('hidden');
        stopRecordBtn.classList.remove('hidden');
        recordingIndicator.classList.remove('hidden');
    };
}
if (stopRecordBtn) {
    stopRecordBtn.onclick = () => {
        if (mediaRecorder && mediaRecorder.state !== 'inactive') mediaRecorder.stop();
        startRecordBtn.classList.remove('hidden');
        stopRecordBtn.classList.add('hidden');
        recordingIndicator.classList.add('hidden');
    };
}

// Analyze upload button
if (analyzeBtn) {
    analyzeBtn.onclick = () => {
        if (!fileInput || !fileInput.files || !fileInput.files[0]) return alert("Please select a file.");
        uploadFile(fileInput.files[0]);
    };
}

// Upload and call server
async function uploadFile(file) {
    const fd = new FormData();
    fd.append('file', file);

    // UI: show loading
    const placeholder = document.getElementById('placeholder');
    const loading = document.getElementById('loading');
    const resultsEl = document.getElementById('results');
    const errEl = document.getElementById('error-message');

    placeholder && placeholder.classList.add('hidden');
    loading && loading.classList.remove('hidden');
    resultsEl && resultsEl.classList.add('hidden');
    errEl && errEl.classList.add('hidden');

    try {
        const res = await fetch('/predict', { method: 'POST', body: fd });
        const data = await res.json();
        if (!res.ok) throw new Error(data && data.error ? data.error : "Server error");
        showResults(data);
    } catch (e) {
        if (errEl) {
            errEl.innerText = e.message || String(e);
            errEl.classList.remove('hidden');
        } else {
            console.error(e);
            alert(e.message || "Error");
        }
    } finally {
        loading && loading.classList.add('hidden');
    }
}

// Show results (image/video)
function showResults(data) {
    // Ensure we have something
    if (!data) {
        const errEl = document.getElementById('error-message');
        if (errEl) { errEl.innerText = "Empty analysis result."; errEl.classList.remove('hidden'); }
        return;
    }

    // Save globally for report creation
    lastData = data;

    const resultsEl = document.getElementById('results');
    resultsEl && resultsEl.classList.remove('hidden');

    // Set face (works for image too)
    const faceEl = document.getElementById('res-face');
    faceEl && (faceEl.innerText = data.face_emotion || '-');

    // Decide if server returned a "video-like" analysis or just an image
    // We consider it "video" if timeline exists or transcript_data exists or there's video_url
    const isVideo = !!(data.timeline && data.timeline.length) || !!data.transcript_data || !!data.video_url || currType === 'video';

    // Show/hide video-specific UI blocks
    const videoBlockIds = ['video-container','timeline-container','speech-card','radar-chart-card','recs-container','download-btn-container'];
    videoBlockIds.forEach(id => {
        const el = document.getElementById(id);
        if (!el) return;
        if (isVideo) el.classList.remove('hidden'); else el.classList.add('hidden');
    });

    // If it's a video and server provided a video url, set player src (prefer server video_url)
    if (isVideo) {
        const vp = document.getElementById('main-video-player');
        if (vp) {
            if (data.video_url) vp.src = data.video_url;
            // if local recorded video was set earlier it will remain
        }
    }

    // Basic metrics (voice/gender/posture) — may be absent for image-mode, so guard
    const voiceEl = document.getElementById('res-voice');
    const genderEl = document.getElementById('res-gender');
    const postureEl = document.getElementById('res-posture');
    voiceEl && (voiceEl.innerText = data.voice_emotion || '-');
    genderEl && (genderEl.innerText = data.gender || '-');
    postureEl && (postureEl.innerText = data.posture || '-');

    // Speech / transcript block
    if (data.transcript_data) {
        const td = data.transcript_data;
        const wpmEl = document.getElementById('res-wpm');
        const fillersEl = document.getElementById('res-fillers');
        const eyeEl = document.getElementById('res-eye');
        wpmEl && (wpmEl.innerText = td.wpm || 0);
        fillersEl && (fillersEl.innerText = td.fillers || 0);
        eyeEl && (eyeEl.innerText = (data.eye_contact || 0) + "%");

        const box = document.getElementById('transcript-box');
        if (box) {
            box.innerHTML = '';
            if (td.segments && td.segments.length) {
                td.segments.forEach(s => {
                    const sp = document.createElement('span');
                    sp.innerText = (s.text || '') + " ";
                    if (s.sentiment === 'positive') sp.className = "highlight-positive";
                    else if (s.sentiment === 'negative') sp.className = "highlight-negative";
                    else sp.className = "highlight-neutral";
                    box.appendChild(sp);
                });
            } else {
                box.innerText = td.text || "No speech detected.";
            }
        }
    } else {
        const box = document.getElementById('transcript-box');
        box && (box.innerText = "No speech detected.");
    }

    // Timeline
    const tl = document.getElementById('timeline-list'); if (tl) tl.innerHTML = '';
    if (isVideo && data.timeline && data.timeline.length) {
        data.timeline.forEach(item => {
            const div = document.createElement('div');
            div.className = "timeline-item p-3 bg-white rounded-xl border border-gray-100 flex justify-between items-center";
            const issues = (item.issues && item.issues.length) ? item.issues.join(', ') : 'No issues';
            const suggestion = item.suggestion || '';
            const timeStr = item.time_str || (item.time !== undefined ? formatTime(item.time) : '0:00');

            div.innerHTML = `
                <div>
                    <span class="inline-block bg-orange-100 text-primary text-xs font-mono px-2 py-1 rounded mr-2">${timeStr}</span>
                    <span class="font-bold text-gray-700 text-sm">${issues}</span>
                    <p class="text-xs text-gray-500 mt-1 ml-2">${suggestion}</p>
                </div>
                <button class="text-xs bg-gray-100 hover:bg-primary hover:text-white text-gray-600 px-3 py-1 rounded-full transition">Jump ▶</button>
            `;
            div.onclick = () => {
                const v = document.getElementById('main-video-player');
                if (v && item.time !== undefined) { v.currentTime = item.time; v.play(); }
            };
            tl.appendChild(div);
        });
    } else if (tl) {
        tl.innerHTML = '<p class="text-center text-gray-400 text-sm p-4">No significant issues detected in timeline.</p>';
    }

    // Radar chart (OCEAN)
    if (data.ocean_scores) {
        try {
            if (chart) {
                try { chart.destroy(); } catch (e) { /* ignore */ }
                chart = null;
            }
            const ctx = document.getElementById('personality-chart');
            if (ctx) {
                chart = new Chart(ctx, {
                    type: 'radar',
                    data: {
                        labels: ['Openness', 'Conscientiousness', 'Extraversion', 'Agreeableness', 'Neuroticism'],
                        datasets: [{
                            label: 'Score',
                            data: Object.values(data.ocean_scores),
                            fill: true,
                            backgroundColor: 'rgba(234, 88, 12, 0.2)',
                            borderColor: '#EA580C',
                            pointBackgroundColor: '#EA580C'
                        }]
                    },
                    options: { scales: { r: { min: 0, max: 1, ticks: { display: false } } }, plugins: { legend: { display: false } } }
                });
            }
        } catch (e) {
            console.error("Chart error", e);
        }
    } else {
        if (chart) { try { chart.destroy(); } catch (e) {} chart = null; }
    }

    // Recommendations
    const rl = document.getElementById('recs-list'); if (rl) rl.innerHTML = '';
    if (data.recommendations && rl) {
        data.recommendations.forEach(r => {
            const li = document.createElement('li');
            li.className = "flex items-start gap-2";
            li.innerHTML = `<span class="text-primary mt-1">✔</span><span>${r}</span>`;
            rl.appendChild(li);
        });
    }

    // ensure download button is visible
    const dlCont = document.getElementById('download-btn-container');
    if (dlCont) {
        if (isVideo || data) dlCont.classList.remove('hidden');
        else dlCont.classList.add('hidden');
    }
}

// helper: format seconds to M:SS
function formatTime(t) {
    const m = Math.floor(t / 60);
    const s = Math.floor(t % 60);
    return `${m}:${s.toString().padStart(2, '0')}`;
}

// Download report
if (downloadBtn) {
    downloadBtn.onclick = async () => {

        if (!lastData) {
            alert("No analysis data found.");
            return;
        }

        const status = document.getElementById('download-status');
        if (status) status.innerText = "Generating...";

        try {
            // Chart exists only for video mode
            let img = null;
            if (typeof chart !== "undefined" && chart !== null) {
                try { img = chart.toBase64Image(); } catch (err) { img = null; }
            }

            const payload = { analysis: lastData, chart_image: img };

            const res = await fetch('/download_report', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify(payload)
            });

            if (!res.ok) {
                const errText = await res.text().catch(()=>null);
                throw new Error(errText || "Failed to generate PDF");
            }

            const blob = await res.blob();
            const url = window.URL.createObjectURL(blob);
            const a = document.createElement('a');
            a.href = url;
            a.download = 'NeuroLens_Report.pdf';
            document.body.appendChild(a);
            a.click();
            a.remove();

            if (status) status.innerText = "Done!";
        } catch (e) {
            console.error("PDF Error:", e);
            if (status) status.innerText = "Error generating report.";
            const errEl = document.getElementById('error-message');
            if (errEl) { errEl.innerText = "Error generating report: " + (e.message || e); errEl.classList.remove('hidden'); }
        }
    };
}

// Reset UI
function resetUI() {
    const placeholder = document.getElementById('placeholder');
    const resultsEl = document.getElementById('results');
    const errEl = document.getElementById('error-message');
    const imgPreview = document.getElementById('image-preview-el');

    placeholder && placeholder.classList.remove('hidden');
    resultsEl && resultsEl.classList.add('hidden');
    errEl && errEl.classList.add('hidden');
    imgPreview && imgPreview.classList.add('hidden');
    if (fileNameEl) fileNameEl.innerText = '';
    if (fileInput) fileInput.value = '';
}
