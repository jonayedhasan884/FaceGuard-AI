

(() => {
    "use strict";

    const csrfToken =
        document.querySelector('meta[name="csrf-token"]')?.content || "";

    const root = document.getElementById("face-verification-root");
    const fullName = root?.dataset.userName || "your account";

    const video = document.getElementById("face-camera");
    const canvas = document.getElementById("face-canvas");
    const startButton = document.getElementById("start-camera");
    const stopButton = document.getElementById("stop-camera");

    let cameraStream = null;

    function showMessage(id, message, type = "info") {
        const element = document.getElementById(id);
        if (!element) return;

        element.className = `alert alert-${type} mt-3`;
        element.textContent = message;
    }

    async function requestJson(url, options = {}) {
        const headers = { ...(options.headers || {}) };

        if (csrfToken) {
            headers["X-CSRFToken"] = csrfToken;
        }

        const response = await fetch(url, {
            ...options,
            headers,
            credentials: "same-origin"
        });

        const data = await response.json().catch(() => ({}));

        if (!response.ok) {
            throw new Error(
                data.message ||
                data.error ||
                data.reason ||
                `Request failed (${response.status})`
            );
        }

        return data;
    }

    // CAMERA
    async function startCamera() {
        try {
            if (!navigator.mediaDevices?.getUserMedia) {
                throw new Error(
                    "Camera access is unavailable. Please use localhost with a supported browser."
                );
            }

            cameraStream = await navigator.mediaDevices.getUserMedia({
                video: { facingMode: "user" },
                audio: false
            });

            video.srcObject = cameraStream;
            await video.play();

            startButton.disabled = true;
            stopButton.disabled = false;

            showMessage(
                "camera-message",
                "Camera is ready. Position your face clearly in the frame.",
                "success"
            );

        } catch (error) {
            showMessage("camera-message", error.message, "danger");
        }
    }

    function stopCamera() {
        if (cameraStream) {
            cameraStream.getTracks().forEach(track => track.stop());
            cameraStream = null;
        }

        video.srcObject = null;
        startButton.disabled = false;
        stopButton.disabled = true;
    }

    async function captureImage() {
        if (!cameraStream || !video.videoWidth) {
            throw new Error(
                "Please start the camera and wait for the preview first."
            );
        }

        canvas.width = video.videoWidth;
        canvas.height = video.videoHeight;

        const context = canvas.getContext("2d");
        context.drawImage(video, 0, 0, canvas.width, canvas.height);

        const blob = await new Promise(resolve => {
            canvas.toBlob(resolve, "image/jpeg", 0.92);
        });

        if (!blob) {
            throw new Error("Could not capture camera image.");
        }

        return blob;
    }

    // ENROLLMENT STATUS
    async function loadStatus() {
        const box = document.getElementById("enrollment-status");
        const enrollmentSection =
            document.getElementById("enrollment-section");
        const verificationSection =
            document.getElementById("verification-section");

        try {
            const data = await requestJson("/api/face/status");

            if (data.enrolled) {
                box.className = "alert alert-success";
                box.textContent =
                    "Your face is registered. You can now verify your identity.";

                enrollmentSection.hidden = true;
                verificationSection.hidden = false;

            } else {
                box.className = "alert alert-warning";
                box.textContent =
                    "Your face is not registered. Please complete face enrollment first.";

                enrollmentSection.hidden = false;
                verificationSection.hidden = true;
            }

        } catch (error) {
            box.className = "alert alert-danger";
            box.textContent = error.message;

            enrollmentSection.hidden = true;
            verificationSection.hidden = true;
        }
    }

    // VERIFICATION HISTORY
    async function loadHistory() {
        const body = document.getElementById("verification-history");

        try {
            const data = await requestJson("/api/face/history");
            const items = data.items || data.history || [];

            body.replaceChildren();

            if (!items.length) {
                const row = body.insertRow();
                const cell = row.insertCell();

                cell.colSpan = 4;
                cell.className = "text-center text-muted";
                cell.textContent = "No verification attempts yet.";

                return;
            }

            items.forEach(item => {
                const row = body.insertRow();

                [
                    item.result || "—",
                    item.similarity == null
                        ? "—"
                        : Number(item.similarity).toFixed(4),
                    item.reason || "—",
                    item.timestamp || "—"
                ].forEach(value => {
                    row.insertCell().textContent = String(value);
                });
            });

        } catch (error) {
            body.replaceChildren();

            const row = body.insertRow();
            const cell = row.insertCell();

            cell.colSpan = 4;
            cell.className = "text-danger";
            cell.textContent = error.message;
        }
    }

    // LOGOUT BUTTON
    function addLogoutButton() {
        const message = document.getElementById("enroll-message");

        const logoutForm = document.createElement("form");
        logoutForm.method = "POST";
        logoutForm.action = "/logout";
        logoutForm.className = "mt-3";

        const csrfInput = document.createElement("input");
        csrfInput.type = "hidden";
        csrfInput.name = "csrf_token";
        csrfInput.value = csrfToken;

        const logoutButton = document.createElement("button");
        logoutButton.type = "submit";
        logoutButton.className = "btn btn-dark";
        logoutButton.textContent = "Logout Now";

        logoutForm.appendChild(csrfInput);
        logoutForm.appendChild(logoutButton);

        message.appendChild(logoutForm);
    }

    // FACE ENROLLMENT
    document.getElementById("enroll-button").addEventListener(
        "click",
        async () => {
            const button = document.getElementById("enroll-button");
            const consent = document.getElementById("face-consent");

            if (!consent.checked) {
                showMessage(
                    "enroll-message",
                    "Please provide consent before enrollment.",
                    "warning"
                );
                return;
            }

            button.disabled = true;
            button.textContent = "Capturing & Registering...";

            try {
                const blob = await captureImage();

                const formData = new FormData();
                formData.append("image", blob, "camera-capture.jpg");
                formData.append("consent", "true");

                const data = await requestJson("/api/face/enroll", {
                    method: "POST",
                    body: formData
                });

                if (data.enrolled && data.pad_result === "Live") {
                    showMessage(
                        "enroll-message",
                        `Congratulations ${fullName}! Your face has been successfully registered. Please log out and log in again to continue with Face Verification.`,
                        "success"
                    );

                    button.disabled = true;
                    button.textContent = "Enrollment Completed";
                    consent.disabled = true;

                    const statusBox =
                        document.getElementById("enrollment-status");

                    statusBox.className = "alert alert-success";
                    statusBox.textContent =
                        "Face enrollment completed. Please log out and log in again.";

                    addLogoutButton();

                } else {
                    showMessage(
                        "enroll-message",
                        data.message || "Enrollment rejected.",
                        "danger"
                    );

                    button.disabled = false;
                    button.textContent = "Capture & Enroll";
                }

            } catch (error) {
                showMessage(
                    "enroll-message",
                    error.message,
                    "danger"
                );

                button.disabled = false;
                button.textContent = "Capture & Enroll";
            }
        }
    );

    // FACE VERIFICATION
    document.getElementById("verify-button").addEventListener(
        "click",
        async () => {
            const button = document.getElementById("verify-button");
            const resultBox =
                document.getElementById("verify-result");

            button.disabled = true;
            button.textContent = "Capturing & Verifying...";

            try {
                const blob = await captureImage();

                const formData = new FormData();
                formData.append("image", blob, "camera-capture.jpg");

                const data = await requestJson("/api/face/verify", {
                    method: "POST",
                    body: formData
                });

                const verified =
                    data.result === "Verified" &&
                    data.verified === true;

                const spoof = data.pad_result === "Spoof";

                resultBox.className = verified
                    ? "alert alert-success"
                    : "alert alert-danger";

                if (spoof) {
                    resultBox.textContent =
                        "Spoof detected. Verification rejected.";

                } else if (verified) {
                    resultBox.textContent =
                        `Yes! This face belongs to ${fullName}. Your identity has been successfully verified.`;

                } else {
                    resultBox.textContent =
                        `No! This face does not belong to ${fullName}. Your identity could not be verified. Please try again with your registered face.`;
                }

                if (data.similarity != null) {
                    resultBox.textContent +=
                        ` Similarity: ${Number(data.similarity).toFixed(4)}`;
                }

                showMessage(
                    "verify-message",
                    "Verification attempt completed.",
                    "info"
                );

                await loadHistory();

            } catch (error) {
                showMessage(
                    "verify-message",
                    error.message,
                    "danger"
                );

            } finally {
                button.disabled = false;
                button.textContent = "Capture & Verify";
            }
        }
    );

    // EVENT LISTENERS
    startButton.addEventListener("click", startCamera);
    stopButton.addEventListener("click", stopCamera);

    window.addEventListener("beforeunload", stopCamera);

    // INITIAL LOAD
    loadStatus();
    loadHistory();

})();
