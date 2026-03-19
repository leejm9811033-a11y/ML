document.addEventListener("DOMContentLoaded", function () {
    const animatedItems = document.querySelectorAll(".fade-up");

    animatedItems.forEach((item, index) => {
        setTimeout(() => {
            item.classList.add("show");
        }, index * 120);
    });

    const bars = document.querySelectorAll(".metric-bar-fill");
    setTimeout(() => {
        bars.forEach((bar, index) => {
            setTimeout(() => {
                const targetWidth = bar.dataset.width || "0";
                bar.style.width = `${targetWidth}%`;
            }, index * 120);
        });
    }, 300);
});