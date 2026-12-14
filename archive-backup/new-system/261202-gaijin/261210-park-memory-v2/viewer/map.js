"use strict";

class ParkMap {
    constructor(data, onSelect) {
        this.mesh = data.mesh;
        this.onSelect = onSelect;
        this.canvas = document.getElementById("flat");
        this.plot = document.getElementById("plot");
        this.meshLayer = document.getElementById("layer-mesh");
        this.routeLayer = document.getElementById("layer-route");
        this.catalogLayer = document.getElementById("layer-catalog");
        this.answerLayer = document.getElementById("layer-answer");
        this.scaleText = document.getElementById("map-scale");
        this.angle = 30;
        this.points = [];
        this.answerPoints = [];
        this.route = [];
        this.selected = null;
        this.use3D = false;
        this.drawRequested = false;
        this.center = this.mesh.v.reduce(([xmin, xmax, ymin, ymax], [x, y]) => [
            Math.min(xmin, x), Math.max(xmax, x), Math.min(ymin, y), Math.max(ymax, y)
        ], [Infinity, -Infinity, Infinity, -Infinity]);
        const [xmin, xmax, ymin, ymax] = this.center;
        this.center = [(xmin + xmax) / 2, (ymin + ymax) / 2];
        this.meshCache = this.cacheMesh(Math.max(1, xmax - xmin), Math.max(1, ymax - ymin));
        this.reset();
        this.bind();
    }

    cacheMesh(width, height) {
        // Reuse the original viewer's offscreen RGB mesh renderer.
        const cache = document.createElement("canvas");
        this.cachePPM = Math.min(2600 / width, 2000 / height);
        cache.width = Math.ceil(width * this.cachePPM) + 16;
        cache.height = Math.ceil(height * this.cachePPM) + 16;
        const context = cache.getContext("2d");
        const [meshX, meshY] = this.center;
        const vertices = this.mesh.v.map(([x, y]) => [
            cache.width / 2 + (x - meshX) * this.cachePPM,
            cache.height / 2 - (y - meshY) * this.cachePPM
        ]);
        context.lineWidth = .75;
        for (const [a, b, c] of this.mesh.f) {
            const rgb = this.mesh.rgb[a].map((channel, i) => (
                Math.round((channel + this.mesh.rgb[b][i] + this.mesh.rgb[c][i]) / 3)
            ));
            context.fillStyle = context.strokeStyle = `rgb(${rgb.join(",")})`;
            context.beginPath();
            context.moveTo(...vertices[a]);
            context.lineTo(...vertices[b]);
            context.lineTo(...vertices[c]);
            context.closePath();
            context.stroke();
            context.fill();
        }
        return cache;
    }

    rotate([x, y]) {
        const rad = this.angle * Math.PI / 180;
        const [cx, cy] = this.center;
        return [
            cx + (x - cx) * Math.cos(rad) - (y - cy) * Math.sin(rad),
            cy + (x - cx) * Math.sin(rad) + (y - cy) * Math.cos(rad)
        ];
    }

    project(position) {
        const [x, y] = this.rotate(position);
        return [450 + (x - this.view.x) * this.view.scale, 340 - (y - this.view.y) * this.view.scale];
    }

    reset() {
        const [xmin, xmax, ymin, ymax] = this.mesh.v.reduce(([xl, xr, yb, yt], vertex) => {
            const [x, y] = this.rotate(vertex);
            return [Math.min(xl, x), Math.max(xr, x), Math.min(yb, y), Math.max(yt, y)];
        }, [Infinity, -Infinity, Infinity, -Infinity]);
        this.fullScale = Math.min(820 / Math.max(1, xmax - xmin), 600 / Math.max(1, ymax - ymin));
        this.view = {x: (xmin + xmax) / 2, y: (ymin + ymax) / 2, scale: this.fullScale};
        if (this.use3D) {
            Plotly.relayout(this.plot, {"scene.camera": this.camera()});
        }
        this.scheduleDraw();
    }

    camera() {
        return {eye: {x: 1.2, y: -1.3, z: 1.5}, up: {x: 0, y: 0, z: 1}};
    }

    focus() {
        if (this.selected?.position) this.focusPoints([this.selected.position], true);
    }

    focusPoints(positions, preserveZoom = false) {
        if (!positions.length) return;
        if (this.use3D) {
            const axes = ["x", "y", "z"];
            const ranges = {};
            axes.forEach((axis, i) => {
                const values = positions.map(position => position[i]);
                const radius = i === 2 ? 6 : 12;
                ranges[`scene.${axis}axis.range`] = [Math.min(...values) - radius, Math.max(...values) + radius];
            });
            Plotly.relayout(this.plot, ranges);
            return;
        }
        const projected = positions.map(position => this.rotate(position));
        const xs = projected.map(position => position[0]);
        const ys = projected.map(position => position[1]);
        const [xmin, xmax, ymin, ymax] = [Math.min(...xs), Math.max(...xs), Math.min(...ys), Math.max(...ys)];
        const fittingScale = Math.min(this.fullScale * 4, 780 / Math.max(1, xmax - xmin), 540 / Math.max(1, ymax - ymin));
        const scale = preserveZoom ? Math.max(this.view.scale, fittingScale) : fittingScale;
        this.view = {x: (xmin + xmax) / 2, y: (ymin + ymax) / 2, scale};
        this.scheduleDraw();
    }

    setAnswers(points) {
        this.answerPoints = points;
        this.scheduleDraw();
    }

    focusAnswers() {
        this.answerLayer.checked = true;
        this.focusPoints(this.answerPoints.map(marker => marker.position));
        this.scheduleDraw();
    }

    update(points, route, selected) {
        this.points = points.filter(point => point.position);
        this.route = route;
        this.selected = selected;
        this.scheduleDraw();
    }

    scheduleDraw() {
        if (this.drawRequested) return;
        this.drawRequested = true;
        requestAnimationFrame(() => {
            this.drawRequested = false;
            if (this.use3D) this.draw3D();
            else this.draw2D();
        });
    }

    draw2D() {
        const context = this.canvas.getContext("2d");
        context.fillStyle = "#f1f5f0";
        context.fillRect(0, 0, 900, 680);
        if (this.meshLayer.checked) {
            const [x, y] = this.project(this.center);
            const scale = this.view.scale / this.cachePPM;
            context.save();
            context.translate(x, y);
            context.rotate(-this.angle * Math.PI / 180);
            context.scale(scale, scale);
            context.drawImage(this.meshCache, -this.meshCache.width / 2, -this.meshCache.height / 2);
            context.restore();
        }
        if (this.routeLayer.checked && this.route.length) {
            context.beginPath();
            context.moveTo(...this.project(this.route[0]));
            for (const point of this.route.slice(1)) context.lineTo(...this.project(point));
            context.strokeStyle = "#bf454a";
            context.lineWidth = 2;
            context.stroke();
        }
        if (this.catalogLayer.checked) {
            for (const marker of this.points) this.drawMarker(context, marker, false);
        }
        if (this.selected?.position) this.drawMarker(context, this.selected, true);
        if (this.answerLayer.checked) {
            for (const marker of this.answerPoints) this.drawAnswerMarker(context, marker);
        }
        const meters = [100, 50, 20, 10, 5, 2, 1, .5, .2, .1].find(n => n * this.view.scale < 150) || .05;
        context.strokeStyle = "#294d57";
        context.lineWidth = 3;
        context.beginPath();
        context.moveTo(20, 655);
        context.lineTo(20 + meters * this.view.scale, 655);
        context.stroke();
        context.fillStyle = "#294d57";
        context.font = "15px system-ui";
        context.fillText(`${meters} m`, 20, 674);
        this.scaleText.textContent = `旋转 ${this.angle}°`;
    }

    drawMarker(context, marker, selected) {
        const [x, y] = this.project(marker.position);
        if (selected && marker.end) {
            context.beginPath();
            context.moveTo(x, y);
            context.lineTo(...this.project(marker.end));
            context.strokeStyle = marker.color;
            context.lineWidth = 3;
            context.stroke();
        }
        context.beginPath();
        context.arc(x, y, selected ? 9 : marker.size, 0, 2 * Math.PI);
        context.fillStyle = marker.color;
        context.fill();
        context.lineWidth = selected ? 3 : 1;
        context.strokeStyle = "white";
        context.stroke();
    }

    drawAnswerMarker(context, marker) {
        const [x, y] = this.project(marker.position);
        context.beginPath();
        context.moveTo(x, y - 11);
        context.lineTo(x + 11, y);
        context.lineTo(x, y + 11);
        context.lineTo(x - 11, y);
        context.closePath();
        context.fillStyle = "#055fb4";
        context.strokeStyle = "white";
        context.lineWidth = 2;
        context.fill();
        context.stroke();
    }

    draw3D() {
        this.scaleText.textContent = "";
        const axis = (points, index) => points.map(point => point[index]);
        const [vertices, triangles] = [this.mesh.v, this.mesh.f];
        const markerPoints = this.catalogLayer.checked ? this.points.slice() : [];
        if (this.selected?.position && !markerPoints.some(marker => marker.id === this.selected.id)) {
            markerPoints.push(this.selected);
        }
        const positions = markerPoints.map(marker => marker.position);
        const answerPositions = this.answerPoints.map(marker => marker.position);
        const traces = [
            {
                type: "mesh3d", x: axis(vertices, 0), y: axis(vertices, 1), z: axis(vertices, 2),
                i: axis(triangles, 0), j: axis(triangles, 1), k: axis(triangles, 2),
                vertexcolor: this.mesh.rgb.map(rgb => `rgb(${rgb.join(",")})`),
                visible: this.meshLayer.checked, hoverinfo: "skip",
                lighting: {ambient: .95, diffuse: .25, specular: .05}
            },
            {
                type: "scatter3d", x: axis(this.route, 0), y: axis(this.route, 1), z: axis(this.route, 2),
                mode: "lines", line: {color: "#bf454a", width: 4}, hoverinfo: "skip",
                visible: this.routeLayer.checked
            },
            {
                type: "scatter3d", x: axis(positions, 0), y: axis(positions, 1), z: axis(positions, 2),
                mode: "markers", text: markerPoints.map(marker => marker.label), hoverinfo: "text",
                customdata: markerPoints.map(marker => [marker.kind, marker.id]),
                marker: {
                    color: markerPoints.map(marker => marker.color),
                    size: markerPoints.map(marker => marker.id === this.selected?.id ? 11 : marker.size),
                    line: {color: "white", width: 1}
                }
            },
            {
                type: "scatter3d", x: axis(answerPositions, 0), y: axis(answerPositions, 1), z: axis(answerPositions, 2),
                mode: "markers", text: this.answerPoints.map(marker => marker.label), hoverinfo: "text",
                customdata: this.answerPoints.map(marker => marker.id ? [marker.kind, marker.id, marker.sessionId] : null),
                marker: {color: "#055fb4", symbol: "diamond", size: 9, line: {color: "white", width: 2}},
                visible: this.answerLayer.checked
            }
        ];
        Plotly.react(this.plot, traces, {
            margin: {l: 0, r: 0, t: 0, b: 0}, showlegend: false,
            paper_bgcolor: "#f1f5f0",
            scene: {
                aspectmode: "data", camera: this.camera(), dragmode: "orbit",
                xaxis: {title: "X (m)"}, yaxis: {title: "Y (m)"}, zaxis: {title: "Z (m)"}
            },
            uirevision: "map_v1"
        }, {responsive: true, displaylogo: false})
            .then(() => {
                if (!this.onPlotClick) {
                    this.onPlotClick = event => {
                        const record = event.points[0]?.customdata;
                        if (record) this.onSelect(...record);
                    };
                    this.plot.on("plotly_click", this.onPlotClick);
                }
            })
            .catch(() => {
                this.toggle3D(false);
                this.scaleText.textContent = "当前浏览器无法渲染三维地图。";
            });
    }

    toggle3D(enabled) {
        this.use3D = enabled;
        this.canvas.classList.toggle("hidden", enabled);
        document.getElementById("flat-tools").classList.toggle("hidden", enabled);
        this.plot.classList.toggle("hidden", !enabled);
        for (const [id, active] of [["map-top", !enabled], ["map-3d", enabled]]) {
            const button = document.getElementById(id);
            button.classList.toggle("active", active);
            button.setAttribute("aria-pressed", active);
        }
        this.scheduleDraw();
    }

    bind() {
        const signal = id => document.getElementById(id);
        signal("map-top").onclick = () => this.toggle3D(false);
        signal("map-3d").onclick = () => this.toggle3D(true);
        signal("map-fit").onclick = () => {
            if (this.use3D) {
                Plotly.relayout(this.plot, {
                    "scene.xaxis.autorange": true, "scene.yaxis.autorange": true, "scene.zaxis.autorange": true
                });
            }
            this.reset();
        };
        signal("map-focus").onclick = () => this.focus();
        signal("rot-ccw").onclick = () => { this.angle = (this.angle + 15) % 360; this.reset(); };
        signal("rot-cw").onclick = () => { this.angle = (this.angle - 15) % 360; this.reset(); };
        signal("rot-reset").onclick = () => { this.angle = 30; this.reset(); };
        for (const layer of [this.meshLayer, this.routeLayer, this.catalogLayer, this.answerLayer]) {
            layer.onchange = () => this.scheduleDraw();
        }
        const canvas = this.canvas;
        const canvasPoint = event => {
            const bounds = canvas.getBoundingClientRect();
            return [
                (event.clientX - bounds.left) * 900 / bounds.width,
                (event.clientY - bounds.top) * 680 / bounds.height
            ];
        };
        let pan;
        canvas.onpointerdown = event => {
            if (event.button !== 0 || pan) return;
            pan = {id: event.pointerId, start: canvasPoint(event), view: {...this.view}, moved: false};
            canvas.setPointerCapture(event.pointerId);
        };
        canvas.onpointermove = event => {
            if (event.pointerId !== pan?.id) return;
            const [x, y] = canvasPoint(event);
            const [dx, dy] = [x - pan.start[0], y - pan.start[1]];
            if (Math.hypot(dx, dy) > 5) pan.moved = true;
            if (!pan.moved) return;
            this.view.x = pan.view.x - dx / this.view.scale;
            this.view.y = pan.view.y + dy / this.view.scale;
            this.scheduleDraw();
        };
        canvas.onpointerup = event => {
            if (event.pointerId !== pan?.id) return;
            const [x, y] = canvasPoint(event);
            if (!pan.moved) {
                let nearest;
                let distance = 13;
                const visibleAnswers = this.answerLayer.checked ? this.answerPoints : [];
                const visibleCatalog = this.catalogLayer.checked ? this.points : [];
                for (const marker of [...visibleAnswers, ...visibleCatalog]) {
                    if (!marker.id) continue;
                    const [px, py] = this.project(marker.position);
                    const markerDistance = Math.hypot(px - x, py - y);
                    if (markerDistance < distance) {
                        distance = markerDistance;
                        nearest = marker;
                    }
                }
                if (nearest) this.onSelect(nearest.kind, nearest.id, nearest.sessionId);
            }
            pan = null;
        };
        canvas.onpointercancel = canvas.onlostpointercapture = () => { pan = null; };
        const zoom = ([x, y], factor) => {
            const old = this.view.scale;
            const scale = Math.max(this.fullScale * .3, Math.min(this.fullScale * 80, old * factor));
            const delta = 1 / old - 1 / scale;
            this.view = {x: this.view.x + (x - 450) * delta, y: this.view.y - (y - 340) * delta, scale};
            this.scheduleDraw();
        };
        canvas.onwheel = event => {
            event.preventDefault();
            const delta = event.deltaY * (event.deltaMode === 1 ? 16 : event.deltaMode === 2 ? canvas.clientHeight : 1);
            zoom(canvasPoint(event), Math.exp(Math.max(-.6, Math.min(.6, -delta / 450))));
        };
        canvas.onkeydown = event => {
            const [x, y] = ({
                ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, 1], ArrowDown: [0, -1]
            })[event.key] || [0, 0];
            if (x || y) {
                this.view.x += x * 60 / this.view.scale;
                this.view.y += y * 60 / this.view.scale;
                this.scheduleDraw();
            } else if (event.key === "+" || event.key === "=") zoom([450, 340], 1.24);
            else if (event.key === "-") zoom([450, 340], 1 / 1.24);
            else return;
            event.preventDefault();
        };
    }
}
