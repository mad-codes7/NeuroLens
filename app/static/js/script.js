// ---------------------------
// GLOBALS
// ---------------------------
let stream;
let mediaRecorder;
let chunks = [];

let currentQuestion = "";
let timerEnabled = false;
let timerSeconds = 0;

let isFullscreen = false;
let analyzing = false;

const startBtn = document.getElementById("start-interview");
const endBtn = document.getElementById("end-interview");
const videoBox = document.getElementById("video-box");
const webcam = document.getElementById("webcam");
const questionBox = document.getElementById("question-box");
const timerBox = document.getElementById("timer-box");
const loader = document.getElementById("loader");
const eyeIndicator = document.getElementById("eye-indicator");


// ---------------------------
// FACE API LOADING
// ---------------------------
Promise.all([
    faceapi.nets.tinyFaceDetector.loadFromUri("https://cdn.jsdelivr.net/npm/face-api.js/weights"),
    faceapi.nets.faceLandmark68TinyNet.loadFromUri("https://cdn.jsdelivr.net/npm/face-api.js/weights")
]).then(() => {
    console.log("Face API models loaded");
});


// ---------------------------
// FULL SCREEN MODE
// ---------------------------
function openFullscreen() {
    videoBox.classList.add("fullscreen");
    videoBox.classList.remove("hidden");
    isFullscreen = true;
}

function closeFullscreen() {
    videoBox.classList.remove("fullscreen");
    isFullscreen = false;
}


// ---------------------------
// START INTERVIEW
// ---------------------------
startBtn.onclick = async () => {
    await startWebcam();
    await fetchNewQuestion();
    openFullscreen();

    startBtn.classList.add("hidden");
    endBtn.classList.remove("hidden");

    if (timerEnabled) startTimer();
};


// ---------------------------
// END INTERVIEW
// ---------------------------
endBtn.onclick = () => {
    stopWebcam();
    closeFullscreen();

    questionBox.innerText = "";
    timerBox.innerText = "";
    loader.style.display = "none";

    startBtn.classList.remove("hidden");
    endBtn.classList.add("hidden");

    alert("Interview finished! PDF report will now download.");

    window.location.href = "/download_report";
};


// ---------------------------
// WEBCAM CONTROL
// ---------------------------
async function startWebcam() {
    stream = await navigator.mediaDevices.getUserMedia({
        video: true,
        audio: true
    });

    webcam.srcObject = stream;

    startEyeTracking();

    return new Promise(resolve => {
        webcam.onloadedmetadata = () => resolve();
    });
}

function stopWebcam() {
    if (stream) {
        stream.getTracks().forEach(t => t.stop());
    }
}


// ---------------------------
// EYE CONTACT TRACKING
// ---------------------------
async function startEyeTracking() {
    setInterval(async () => {
        const detections = await faceapi
            .detectAllFaces(webcam, new faceapi.TinyFaceDetectorOptions())
            .withFaceLandmarks(true);

        if (!detections || detections.length === 0) {
            eyeIndicator.style.background = "red";
            return;
        }

        const landmarks = detections[0].landmarks;
        const leftEye = landmarks.getLeftEye();
        const rightEye = landmarks.getRightEye();

        // Rough detection: Check if eyes facing camera
        const eyeWidth = Math.abs(leftEye[3].x - leftEye[0].x);

        if (eyeWidth > 12) {
            // eyes straight
            eyeIndicator.style.background = "limegreen";
        } else {
            // looking away
            eyeIndicator.style.background = "red";
        }

    }, 300);
}


// ---------------------------
// TIMER
// ---------------------------
function startTimer() {
    timerSeconds = 45;
    timerBox.innerText = `⏳ ${timerSeconds}s`;

    const interval = setInterval(() => {
        if (!isFullscreen) {
            clearInterval(interval);
            return;
        }

        timerSeconds--;
        timerBox.innerText = `⏳ ${timerSeconds}s`;

        if (timerSeconds <= 0) {
            clearInterval(interval);
            processAnswer();
        }
    }, 1000);
}


// ---------------------------
// FETCH NEW QUESTION
// ---------------------------
async function fetchNewQuestion() {
    const res = await fetch("/generate_interview_question");
    const data = await res.json();

    currentQuestion = data.question;
    questionBox.innerText = currentQuestion;

    playAIQuestionVoice(currentQuestion);
}


// ---------------------------
// AI VOICE GENERATION
// ---------------------------
function playAIQuestionVoice(text) {
    const utter = new SpeechSynthesisUtterance(text);
    utter.pitch = 1;
    utter.rate = 1;
    utter.volume = 1;

    speechSynthesis.speak(utter);
}


// ---------------------------
// PROCESS USER ANSWER
// ---------------------------
async function processAnswer() {
    if (analyzing) return;

    analyzing = true;
    loader.style.display = "block";

    // Stop webcam temporarily
    webcam.style.display = "none";

    // Record audio/video for analysis
    const answerBlob = await recordAnswerBlob();

    // Send to backend
    const fd = new FormData();
    fd.append("video", answerBlob);

    const res = await fetch("/process_interview_answer", {
        method: "POST",
        body: fd
    });

    const data = await res.json();
    console.log("AI Follow-up:", data);

    // Show next question
    loader.style.display = "none";
    webcam.style.display = "block";

    analyzing = false;

    await fetchNewQuestion();
}


// ---------------------------
// RECORD ANSWER
// ---------------------------
function recordAnswerBlob() {
    return new Promise(resolve => {
        chunks = [];

        mediaRecorder = new MediaRecorder(stream, { mimeType: "video/webm" });

        mediaRecorder.ondataavailable = e => {
            if (e.data.size > 0) chunks.push(e.data);
        };

        mediaRecorder.onstop = () => {
            const blob = new Blob(chunks, { type: "video/webm" });
            resolve(blob);
        };

        mediaRecorder.start();
        setTimeout(() => mediaRecorder.stop(), 3000); // capture last 3 sec
    });
}
