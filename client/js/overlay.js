/**
 * @fileoverview Shared `<canvas>` callout renderer using precision bounding-box lock-on
 * outlines, corner brackets, directional pointer arrows, collision-nudged tag pills,
 * and optional front-camera horizontal mirroring.
 */

/**
 * Render vision detections onto a 2D canvas context.
 *
 * @param {CanvasRenderingContext2D} ctx Target overlay canvas context.
 * @param {number} width Canvas pixel width.
 * @param {number} height Canvas pixel height.
 * @param {Object|null} data Backend response containing `detections` and `targets`.
 * @param {Object} [options] Rendering behavior flags.
 * @param {Set<number>} [options.selectedIndices] Selected detection indices (Image Analyzer).
 * @param {Set<string>} [options.selectedLabels] Normalized selected labels (Live Camera).
 * @param {boolean} [options.showAll=false] Draw all open detections when no target is selected.
 * @param {boolean} [options.mirrorX=false] Flip horizontal coordinates and left/right directions for mirrored front cameras while keeping text readable.
 * @param {boolean} [options.simpleRectLabel=false] Draw only a clean rectangle and object label (no leader line, dots, arrows, percentages, or 3D/direction tags).
 * @returns {void}
 */
function drawDetectionsOverlay(ctx, width, height, data, options = {}) {
  const detections = (data && Array.isArray(data.detections)) ? data.detections : [];
  const targets = (data && Array.isArray(data.targets)) ? data.targets : [];
  const selectedIndices = (options && options.selectedIndices instanceof Set && options.selectedIndices.size > 0)
    ? options.selectedIndices
    : null;
  const selectedLabels = (options && options.selectedLabels instanceof Set && options.selectedLabels.size > 0)
    ? options.selectedLabels
    : null;
  const hasExplicitSelection = Boolean(selectedIndices || selectedLabels);
  const hasTargets = targets.length > 0;
  const showAll = Boolean(options && options.showAll);
  const mirrorX = Boolean(options && options.mirrorX);
  const simpleRectLabel = Boolean(options && options.simpleRectLabel);
  let anyTargetMatch = false;
  const placedTags = [];

  function mirrorDirection(dir) {
    if (!dir || !mirrorX) return dir;
    if (dir.includes("left")) return dir.replace("left", "right");
    if (dir.includes("right")) return dir.replace("right", "left");
    return dir;
  }

  function overlapsAny(rect) {
    return placedTags.some(p =>
      rect.x < p.x + p.w && rect.x + rect.w > p.x &&
      rect.y < p.y + p.h && rect.y + rect.h > p.y
    );
  }

  function drawRoundedRect(x, y, w, h, r) {
    const rad = Math.max(0, Math.min(r, w / 2, h / 2));
    ctx.beginPath();
    ctx.moveTo(x + rad, y);
    ctx.arcTo(x + w, y, x + w, y + h, rad);
    ctx.arcTo(x + w, y + h, x, y + h, rad);
    ctx.arcTo(x, y + h, x, y, rad);
    ctx.arcTo(x, y, x + w, y, rad);
    ctx.closePath();
  }

  function drawCornerBrackets(x1, y1, x2, y2, len) {
    ctx.beginPath();
    // Top-left
    ctx.moveTo(x1, y1 + len);
    ctx.lineTo(x1, y1);
    ctx.lineTo(x1 + len, y1);
    // Top-right
    ctx.moveTo(x2 - len, y1);
    ctx.lineTo(x2, y1);
    ctx.lineTo(x2, y1 + len);
    // Bottom-right
    ctx.moveTo(x2, y2 - len);
    ctx.lineTo(x2, y2);
    ctx.lineTo(x2 - len, y2);
    // Bottom-left
    ctx.moveTo(x1 + len, y2);
    ctx.lineTo(x1, y2);
    ctx.lineTo(x1, y2 - len);
    ctx.stroke();
  }

  function drawArrowHead(fromX, fromY, tipX, tipY, size) {
    const angle = Math.atan2(tipY - fromY, tipX - fromX);
    const spread = 0.48;
    ctx.beginPath();
    ctx.moveTo(tipX, tipY);
    ctx.lineTo(tipX - size * Math.cos(angle - spread), tipY - size * Math.sin(angle - spread));
    ctx.lineTo(tipX - size * Math.cos(angle + spread), tipY - size * Math.sin(angle + spread));
    ctx.closePath();
  }

  for (let idx = 0; idx < detections.length; idx++) {
    const d = detections[idx];
    const normLabel = String(d.label || "").trim().toLowerCase();
    const isSelected = Boolean(
      (selectedIndices && selectedIndices.has(idx)) ||
      (selectedLabels && selectedLabels.has(normLabel))
    );
    const isPromptMatch = Boolean(d.is_target_match);
    if (isPromptMatch) anyTargetMatch = true;

    const shouldDraw = hasExplicitSelection
      ? isSelected
      : (showAll ? true : (hasTargets ? isPromptMatch : false));
    if (!shouldDraw) continue;

    const b = d.bounding_box;
    if (!b) continue;
    const rawX1 = Math.max(0, Math.min(width, b.x1));
    const y1 = Math.max(0, Math.min(height, b.y1));
    const rawX2 = Math.max(0, Math.min(width, b.x2));
    const y2 = Math.max(0, Math.min(height, b.y2));
    const x1 = mirrorX ? (width - rawX2) : rawX1;
    const x2 = mirrorX ? (width - rawX1) : rawX2;

    const boxW = Math.max(4, x2 - x1);
    const boxH = Math.max(4, y2 - y1);
    const cx = (x1 + x2) / 2;
    const cy = (y1 + y2) / 2;

    const isTarget = isPromptMatch || isSelected;
    const accentColor = isTarget ? "#f59e0b" : "#2dd4bf";

    if (simpleRectLabel) {
      const label = String(d.label || "");
      const fs = Math.max(12, Math.round(width / 50));
      ctx.font = `600 ${fs}px system-ui, Arial, sans-serif`;
      const padX = 8;
      const padY = 4;
      const tw = ctx.measureText(label).width;
      const tagW = Math.min(width - 8, tw + padX * 2);
      const tagH = fs + padY * 2;

      const tagX = Math.max(4, Math.min(width - tagW - 4, x1));
      const preferTopY = y1 - tagH >= 4 ? (y1 - tagH) : Math.min(height - tagH - 4, y1 + 2);
      const candidate = { x: tagX, y: preferTopY, w: tagW, h: tagH };
      for (let attempt = 0; attempt < 5 && overlapsAny(candidate); attempt++) {
        const shiftedY = candidate.y + tagH + 4;
        if (shiftedY + tagH <= height - 4) {
          candidate.y = shiftedY;
        }
      }
      placedTags.push(candidate);

      ctx.save();
      ctx.strokeStyle = "rgba(7, 8, 15, 0.85)";
      ctx.lineWidth = 4.5;
      ctx.strokeRect(x1, y1, boxW, boxH);

      ctx.strokeStyle = accentColor;
      ctx.lineWidth = 2.4;
      ctx.strokeRect(x1, y1, boxW, boxH);

      ctx.fillStyle = accentColor;
      ctx.fillRect(candidate.x, candidate.y, candidate.w, candidate.h);

      ctx.fillStyle = "#07080f";
      ctx.textBaseline = "middle";
      ctx.fillText(label, candidate.x + padX, candidate.y + candidate.h / 2 + 0.5, candidate.w - padX * 2);
      ctx.restore();
      continue;
    }

    const fillTint = isTarget
      ? "rgba(245, 158, 11, 0.11)"
      : "rgba(45, 212, 191, 0.05)";

    const confPart = d.confidence == null ? "" : ` ${(d.confidence * 100).toFixed(0)}%`;
    const dirText = (isTarget && d.spatial && d.spatial.direction)
      ? mirrorDirection(d.spatial.direction)
      : "";
    const dirPart = dirText ? ` · ${dirText}` : "";
    const label = String(d.label) + confPart + dirPart;

    const fs = Math.max(12, Math.round(width / 50));
    ctx.font = `600 ${fs}px system-ui, Arial, sans-serif`;
    const padX = 10;
    const padY = 5;
    const tw = ctx.measureText(label).width;
    const tagW = Math.min(width - 12, tw + padX * 2);
    const tagH = fs + padY * 2;

    // Position label cleanly near the outlined object (above top edge when room, else below/side).
    let tagX = Math.max(6, Math.min(width - tagW - 6, cx - tagW / 2));
    let tagY = y1 - tagH - 12;
    let goDown = false;
    if (tagY < 6) {
      tagY = y2 + 12;
      goDown = true;
    }
    if (tagY + tagH > height - 6) {
      const goLeft = cx > width * 0.55;
      const stepX = Math.max(24, Math.round(width * 0.06));
      tagX = goLeft ? (x1 - tagW - 14) : (x2 + 14);
      if (tagX < 6 || tagX + tagW > width - 6) {
        tagX = goLeft ? (cx - stepX - tagW) : (cx + stepX);
      }
      tagX = Math.max(6, Math.min(width - tagW - 6, tagX));
      tagY = Math.max(6, Math.min(height - tagH - 6, cy - tagH / 2));
    }

    // Nudge tag vertically if another label already occupies that spot.
    let candidate = { x: tagX, y: tagY, w: tagW, h: tagH };
    const nudgeDir = goDown ? 1 : -1;
    for (let attempt = 0; attempt < 6 && overlapsAny(candidate); attempt++) {
      const nextY = candidate.y + nudgeDir * (tagH + 6);
      if (nextY >= 6 && nextY + tagH <= height - 6) {
        candidate.y = nextY;
      } else {
        const altY = tagY - nudgeDir * (attempt + 1) * (tagH + 6);
        if (altY >= 6 && altY + tagH <= height - 6) candidate.y = altY;
      }
    }
    placedTags.push(candidate);

    ctx.save();

    // 1. Object perimeter outline + precision corner brackets for selected / target items
    const boxRadius = Math.min(10, boxW * 0.12, boxH * 0.12);
    drawRoundedRect(x1, y1, boxW, boxH, boxRadius);
    ctx.fillStyle = fillTint;
    ctx.fill();

    if (isTarget) {
      ctx.strokeStyle = "rgba(7, 8, 15, 0.72)";
      ctx.lineWidth = 3.5;
      ctx.stroke();

      ctx.strokeStyle = accentColor;
      ctx.globalAlpha = 0.72;
      ctx.lineWidth = 1.6;
      ctx.stroke();
      ctx.globalAlpha = 1;

      const cornerLen = Math.max(10, Math.min(24, Math.min(boxW, boxH) * 0.25));
      ctx.lineCap = "round";
      ctx.lineJoin = "round";
      ctx.strokeStyle = "rgba(7, 8, 15, 0.85)";
      ctx.lineWidth = 5;
      drawCornerBrackets(x1, y1, x2, y2, cornerLen);

      ctx.strokeStyle = accentColor;
      ctx.lineWidth = 2.8;
      drawCornerBrackets(x1, y1, x2, y2, cornerLen);
    } else {
      ctx.setLineDash([5, 4]);
      ctx.strokeStyle = "rgba(45, 212, 191, 0.65)";
      ctx.lineWidth = 1.4;
      ctx.stroke();
      ctx.setLineDash([]);
    }

    // 2. Leader line & directional pointer arrow pointing to the object's center reticle
    const tagMidX = candidate.x + candidate.w / 2;
    const tagMidY = candidate.y + candidate.h / 2;
    let startX = tagMidX;
    let startY = tagMidY;
    if (candidate.y + candidate.h <= y1 + 4) {
      startY = candidate.y + candidate.h;
    } else if (candidate.y >= y2 - 4) {
      startY = candidate.y;
    } else {
      startX = tagMidX < cx ? (candidate.x + candidate.w) : candidate.x;
    }

    const dotRadius = isTarget ? Math.max(4.5, width / 115) : Math.max(3.5, width / 145);
    const dx = cx - startX;
    const dy = cy - startY;
    const dist = Math.hypot(dx, dy) || 1;
    const stopDist = dotRadius + (isTarget ? 7 : 4);
    const tipX = dist > stopDist ? cx - (dx / dist) * stopDist : cx;
    const tipY = dist > stopDist ? cy - (dy / dist) * stopDist : cy;

    let elbowX = startX;
    let elbowY = tipY;
    if (startY === tagMidY) {
      const elbowOffset = Math.max(8, Math.round(width * 0.018));
      elbowX = startX < cx ? Math.min(cx, startX + elbowOffset) : Math.max(cx, startX - elbowOffset);
      elbowY = startY;
    } else {
      elbowX = startX;
      elbowY = startY + (tipY - startY) * 0.42;
    }

    ctx.lineCap = "round";
    ctx.lineJoin = "round";
    ctx.strokeStyle = "rgba(7, 8, 15, 0.85)";
    ctx.lineWidth = isTarget ? 4.5 : 3.2;
    ctx.beginPath();
    ctx.moveTo(startX, startY);
    ctx.lineTo(elbowX, elbowY);
    ctx.lineTo(tipX, tipY);
    ctx.stroke();

    ctx.strokeStyle = accentColor;
    ctx.lineWidth = isTarget ? 2.4 : 1.7;
    ctx.beginPath();
    ctx.moveTo(startX, startY);
    ctx.lineTo(elbowX, elbowY);
    ctx.lineTo(tipX, tipY);
    ctx.stroke();

    if (isTarget && dist > stopDist + 4) {
      const arrowSize = Math.max(7, Math.round(width / 75));
      drawArrowHead(elbowX, elbowY, tipX, tipY, arrowSize);
      ctx.fillStyle = accentColor;
      ctx.fill();
      ctx.strokeStyle = "#07080f";
      ctx.lineWidth = 1.2;
      ctx.stroke();
    }

    // 3. Center target reticle + anchor dot
    if (isTarget) {
      const ringR = dotRadius + 5;
      ctx.strokeStyle = "rgba(7, 8, 15, 0.78)";
      ctx.lineWidth = 3.2;
      ctx.beginPath();
      ctx.arc(cx, cy, ringR, 0, Math.PI * 2);
      ctx.stroke();

      ctx.strokeStyle = accentColor;
      ctx.lineWidth = 1.8;
      ctx.beginPath();
      ctx.arc(cx, cy, ringR, 0, Math.PI * 2);
      ctx.stroke();
    }
    ctx.fillStyle = accentColor;
    ctx.beginPath();
    ctx.arc(cx, cy, dotRadius, 0, Math.PI * 2);
    ctx.fill();
    ctx.strokeStyle = "#07080f";
    ctx.lineWidth = 1.5;
    ctx.stroke();

    // 4. High-contrast floating tag pill
    drawRoundedRect(candidate.x, candidate.y, candidate.w, candidate.h, 8);
    ctx.fillStyle = isTarget ? accentColor : "rgba(11, 13, 24, 0.92)";
    ctx.fill();
    ctx.strokeStyle = isTarget ? "rgba(7, 8, 15, 0.55)" : accentColor;
    ctx.lineWidth = isTarget ? 1.8 : 1.4;
    ctx.stroke();

    ctx.fillStyle = isTarget ? "#07080f" : "#f8fafc";
    ctx.textBaseline = "middle";
    ctx.fillText(label, candidate.x + padX, tagMidY + 0.5, candidate.w - padX * 2);
    ctx.restore();
  }

  if (targets.length > 0 && !anyTargetMatch) {
    const banner = `Target not found: ${targets.join(", ")}`;
    const fs = Math.max(12, Math.round(width / 50));
    ctx.font = `600 ${fs}px system-ui, Arial, sans-serif`;
    const tw = ctx.measureText(banner).width;
    const padX = 12;
    const boxH = fs + 12;
    ctx.fillStyle = "rgba(11, 13, 24, 0.9)";
    ctx.fillRect(10, 10, Math.min(width - 20, tw + padX * 2), boxH);
    ctx.strokeStyle = "#f59e0b";
    ctx.lineWidth = 1.5;
    ctx.strokeRect(10, 10, Math.min(width - 20, tw + padX * 2), boxH);
    ctx.fillStyle = "#fbbf24";
    ctx.textBaseline = "alphabetic";
    ctx.fillText(banner, 10 + padX, 10 + fs + 2);
  }
}
