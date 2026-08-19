document.addEventListener("DOMContentLoaded", () => {
    const bellXInput = document.getElementById("bell-x");
    const valX = document.getElementById("val-x");

    const bellYInput = document.getElementById("bell-y");
    const valY = document.getElementById("val-y");

    const minFreqInput = document.getElementById("min-freq");
    const valMinFreq = document.getElementById("val-min-freq");

    const maxFreqInput = document.getElementById("max-freq");
    const valMaxFreq = document.getElementById("val-max-freq");

    const dbInput = document.getElementById("source-db");
    const valDb = document.getElementById("val-db");

    const loadingOverlay = document.getElementById("loading-overlay");
    const heatmapImg = document.getElementById("heatmap-img");
    const placeholder = document.getElementById("placeholder");

    // Sync sliders with text values
    const syncSlider = (input, display) => {
        input.addEventListener("input", () => {
            display.textContent = input.value;
            debouncedGenerate();
        });
    };

    // Debounce function to prevent overwhelming the server while dragging
    const debounce = (func, delay) => {
        let timeoutId;
        return (...args) => {
            clearTimeout(timeoutId);
            timeoutId = setTimeout(() => {
                func.apply(null, args);
            }, delay);
        };
    };

    const generateHeatmap = async () => {
        // Show loading state
        loadingOverlay.classList.remove("hidden");
        // Don't hide the old image so it doesn't flicker, just dim it
        heatmapImg.style.opacity = 0.5;
        placeholder.classList.add("hidden");

        const payload = {
            bell_x: parseFloat(bellXInput.value),
            bell_y: parseFloat(bellYInput.value),
            source_db: parseFloat(dbInput.value),
            resolution: 150,
            min_freq: parseFloat(minFreqInput.value),
            max_freq: parseFloat(maxFreqInput.value)
        };

        try {
            const response = await fetch("/api/predict", {
                method: "POST",
                headers: {
                    "Content-Type": "application/json"
                },
                body: JSON.stringify(payload)
            });

            if (!response.ok) {
                throw new Error("Network response was not ok");
            }

            const data = await response.json();
            
            if (data.error) {
                throw new Error(data.error);
            }

            // Display Image
            heatmapImg.src = data.image_base64;
            heatmapImg.style.opacity = 1.0;
            heatmapImg.classList.remove("hidden");

        } catch (error) {
            console.error("Prediction failed:", error);
            placeholder.classList.remove("hidden");
            heatmapImg.classList.add("hidden");
        } finally {
            // Hide loading state
            loadingOverlay.classList.add("hidden");
        }
    };

    const debouncedGenerate = debounce(generateHeatmap, 300);

    syncSlider(bellXInput, valX);
    syncSlider(bellYInput, valY);
    syncSlider(minFreqInput, valMinFreq);
    syncSlider(maxFreqInput, valMaxFreq);
    syncSlider(dbInput, valDb);
    
    // Initial generation on load
    generateHeatmap();
});
