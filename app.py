from __future__ import annotations

from pathlib import Path

import pandas as pd
import streamlit as st
from PIL import Image

from utils.predictions import CLASS_NAMES, predict_image


PROJECT_ROOT = Path(__file__).resolve().parent
LOGO_PATH = PROJECT_ROOT / "assets" / "logo.jpg"

PRIMARY = "#213E63"
PRIMARY_DARK = "#16273F"
SECONDARY = "#8FC5DA"
ACCENT = "#E3B04B"
BACKGROUND = "#F4F7FB"
SURFACE = "#FFFFFF"
TEXT = "#14213D"


st.set_page_config(
	page_title="FAMA | Animal Disease Dashboard",
	page_icon=str(LOGO_PATH) if LOGO_PATH.exists() else "🐄",
	layout="wide",
	initial_sidebar_state="auto",
)


def inject_styles() -> None:
	st.markdown(
		f"""
		<style>
			.stApp {{
				background:
					radial-gradient(circle at 8% 8%, rgba(143, 197, 218, 0.25), transparent 30%),
					radial-gradient(circle at 90% 4%, rgba(227, 176, 75, 0.16), transparent 24%),
					linear-gradient(180deg, {BACKGROUND} 0%, #ECF2F8 100%);
				color: {TEXT};
			}}

			header[data-testid="stHeader"] {{
				background: transparent;
				box-shadow: none !important;
				padding: 0.35rem 0 !important;
				min-height: 0 !important;
			}}

			header[data-testid="stHeader"] > div {{
				background: transparent !important;
				border-radius: 0 !important;
				box-shadow: none !important;
			}}

			[data-testid="collapsedControl"] {{
				position: fixed;
				top: 0.75rem;
				left: 0.75rem;
				z-index: 1002;
				opacity: 1 !important;
				visibility: visible !important;
				background: rgba(255, 255, 255, 0.96);
				border: 1px solid rgba(33, 62, 99, 0.18);
				border-radius: 999px;
				box-shadow: 0 10px 24px rgba(16, 35, 68, 0.12);
				width: 2.5rem;
				height: 2.5rem;
				display: flex;
				align-items: center;
				justify-content: center;
			}}

			[data-testid="collapsedControl"] button {{
				color: {PRIMARY_DARK};
				padding: 0;
			}}

			[data-testid="collapsedControl"] svg {{
				fill: {PRIMARY_DARK};
				opacity: 1;
			}}

			.block-container {{
				padding-top: 1rem;
				padding-bottom: 1.5rem;
				max-width: 100%;
				padding-left: 1.2rem;
				padding-right: 1.2rem;
			}}

			div[data-testid="stAppViewContainer"] {{
				overflow-x: hidden;
			}}

			section[data-testid="stMain"] {{
				width: 100%;
			}}

			section[data-testid="stMain"] > div {{
				width: 100%;
				max-width: none;
			}}

			section[data-testid="stSidebar"] > div {{
				background: linear-gradient(180deg, rgba(22, 39, 63, 0.97), rgba(33, 62, 99, 0.96));
				border-right: 1px solid rgba(255, 255, 255, 0.16);
				padding-top: 0.65rem;
			}}

			section[data-testid="stSidebar"] .stMarkdown,
			section[data-testid="stSidebar"] .stRadio,
			section[data-testid="stSidebar"] .stCheckbox {{
				color: #EAF2FF;
			}}

			section[data-testid="stSidebar"] .stCheckbox label,
			section[data-testid="stSidebar"] .stCheckbox p,
			section[data-testid="stSidebar"] .stCheckbox span {{
				color: #EAF2FF !important;
				font-weight: 600;
			}}

			.sidebar-title {{
				color: #FFFFFF;
				font-size: 1.1rem;
				font-weight: 800;
				margin: 0.65rem 0 0.35rem;
			}}

			.sidebar-copy {{
				color: rgba(234, 242, 255, 0.88);
				font-size: 0.9rem;
				line-height: 1.55;
			}}

			.sidebar-panel {{
				padding: 0.75rem 0.8rem;
				border-radius: 14px;
				background: rgba(255, 255, 255, 0.10);
				border: 1px solid rgba(255, 255, 255, 0.18);
				margin-top: 0.45rem;
			}}

			.section-card {{
				padding: 1rem;
				border-radius: 12px;
				background: rgba(255, 255, 255, 0.96);
				border: 1px solid rgba(33, 62, 99, 0.06);
				box-shadow: 0 8px 18px rgba(16, 35, 68, 0.06);
			}}

			.hero-card, .glass-card, .result-card, .info-card, .analytics-card {{
				background: rgba(255, 255, 255, 0.82);
				border: 1px solid rgba(33, 62, 99, 0.10);
				border-radius: 24px;
				box-shadow: 0 18px 45px rgba(16, 35, 68, 0.08);
				backdrop-filter: blur(10px);
			}}

			.hero-card {{
				padding: 0.15rem 0 0.45rem;
				background: transparent;
				border: none;
				box-shadow: none;
				backdrop-filter: none;
			}}

			.eyebrow {{
				display: inline-block;
				padding: 0.45rem 0.9rem;
				border-radius: 999px;
				background: rgba(33, 62, 99, 0.08);
				color: {PRIMARY_DARK};
				font-size: 1.1rem;
				font-weight: 900;
				letter-spacing: 0.02em;
				text-transform: uppercase;
				margin-bottom: 1rem;
			}}

			.hero-title {{
				color: {PRIMARY_DARK};
				font-size: clamp(1.8rem, 4vw, 2.8rem);
				line-height: 1.03;
				font-weight: 800;
				margin: 0;
			}}

			.hero-subtitle {{
				font-size: 1.03rem;
				line-height: 1.7;
				color: rgba(20, 33, 61, 0.78);
				margin-top: 0.9rem;
				max-width: 48rem;
			}}

			.section-title {{
				color: {PRIMARY_DARK};
				font-size: 1.35rem;
				font-weight: 800;
				margin-bottom: 0.2rem;
			}}

			.disclaimer-mark {{
				display: inline-flex;
				align-items: center;
				justify-content: center;
				width: 1.35rem;
				height: 1.35rem;
				margin-right: 0.45rem;
				border-radius: 999px;
				background: rgba(220, 38, 38, 0.12);
				color: #C81E1E;
				font-size: 0.9rem;
				font-weight: 900;
				line-height: 1;
				vertical-align: middle;
			}}

			.app-footer {{
				margin-top: 1.5rem;
				padding: 1rem 1.15rem;
				border-radius: 16px;
				background: rgba(255, 255, 255, 0.82);
				border: 1px solid rgba(33, 62, 99, 0.08);
				box-shadow: 0 8px 18px rgba(16, 35, 68, 0.05);
				color: rgba(20, 33, 61, 0.74);
				font-size: 0.92rem;
				line-height: 1.55;
			}}

			.app-footer strong {{
				color: {PRIMARY_DARK};
			}}

			.logo-wrap {{
				width: 100%;
				max-width: 110px;
			}}

			.metric-card {{
				padding: 1rem 1rem 0.9rem;
				border-radius: 20px;
				background: linear-gradient(180deg, rgba(255,255,255,0.96), rgba(244,247,251,0.92));
				border: 1px solid rgba(33, 62, 99, 0.09);
				box-shadow: 0 8px 24px rgba(16, 35, 68, 0.06);
			}}

			.metric-label {{
				color: rgba(20, 33, 61, 0.64);
				font-size: 0.88rem;
				letter-spacing: 0.03em;
				text-transform: uppercase;
				margin-bottom: 0.25rem;
				font-weight: 700;
			}}

			.metric-value {{
				color: {PRIMARY_DARK};
				font-size: 1.55rem;
				font-weight: 800;
				margin: 0;
			}}

			.metric-note {{
				color: rgba(20, 33, 61, 0.68);
				font-size: 0.9rem;
				margin-top: 0.35rem;
			}}

			.stFileUploader > div {{
				border-radius: 18px;
			}}

			[data-testid="stFileUploaderDropzone"] {{
				display: flex;
				align-items: center;
				justify-content: space-between;
				gap: 0.8rem;
				background: rgba(255, 255, 255, 0.98);
				border: 1px dashed rgba(33, 62, 99, 0.14);
				padding: 0.6rem;
				border-radius: 8px;
			}}

			[data-testid="stFileUploaderDropzone"] > div {{
				display: flex;
				align-items: center;
				gap: 0.6rem;
			}}

			[data-testid="stFileUploaderDropzone"] button {{
				border-radius: 8px;
				padding: 0.45rem 0.8rem;
				border: 1px solid rgba(33, 62, 99, 0.12);
				background: #fff;
				color: {PRIMARY_DARK};
				font-weight: 700;
				margin-left: 0.6rem;
				box-shadow: 0 6px 14px rgba(16,35,68,0.06);
				font-size: 0.92rem;
			}}

			.section-copy {{
				color: rgba(20, 33, 61, 0.72);
				margin-bottom: 1rem;
			}}

			.prediction-title {{
				font-size: 1.45rem;
				font-weight: 800;
				color: {PRIMARY_DARK};
				margin: 0 0 0.25rem 0;
			}}

			.prediction-label {{
				font-size: 1rem;
				color: rgba(20, 33, 61, 0.70);
				margin-bottom: 0.9rem;
			}}

			.confidence-pill {{
				display: inline-flex;
				align-items: center;
				gap: 0.45rem;
				padding: 0.45rem 0.8rem;
				border-radius: 999px;
				background: rgba(143, 197, 218, 0.20);
				color: {PRIMARY_DARK};
				font-weight: 700;
			}}

			.footer-note {{
				color: rgba(20, 33, 61, 0.65);
				font-size: 0.9rem;
				line-height: 1.65;
			}}

			.analytics-note {{
				color: rgba(20, 33, 61, 0.70);
				font-size: 0.95rem;
				margin-top: 0.45rem;
			}}

			@media (max-width: 900px) {{
				.block-container {{
					padding-left: 0.65rem;
					padding-right: 0.65rem;
				}}

				[data-testid="collapsedControl"] {{
					top: 0.55rem;
					left: 0.55rem;
					width: 2.35rem;
					height: 2.35rem;
				}}

				.hero-card, .glass-card, .result-card, .info-card, .analytics-card {{
					border-radius: 18px;
				}}

				.section-card {{
					padding: 1rem;
					border-radius: 18px;
				}}

				.metric-card {{
					border-radius: 16px;
					padding: 0.9rem 0.9rem 0.85rem;
				}}

				.metric-value {{
					font-size: 1.3rem;
				}}

				.metric-label {{
					font-size: 0.8rem;
				}}

				.hero-subtitle {{
					font-size: 0.95rem;
					line-height: 1.55;
				}}

				.hero-title {{
					font-size: clamp(1.45rem, 6vw, 2rem);
				}}

				.eyebrow {{
					font-size: 0.92rem;
					padding: 0.4rem 0.75rem;
				}}

				.section-title {{
					font-size: 1.15rem;
				}}

				[data-testid="stFileUploaderDropzone"] {{
					flex-direction: column;
					align-items: stretch;
					gap: 0.55rem;
				}}

				[data-testid="stFileUploaderDropzone"] button {{
					margin-left: 0;
					width: 100%;
				}}

				[data-testid="stFileUploaderDropzone"] > div {{
					width: 100%;
					justify-content: space-between;
				}}

				.app-footer {{
					padding: 0.9rem 1rem;
					border-radius: 14px;
				}}

				section[data-testid="stSidebar"] > div {{
					padding-top: 0.5rem;
				}}
			}}

			@media (min-width: 1200px) {{
				.block-container {{
					padding-left: 1.8rem;
					padding-right: 1.8rem;
				}}

				section[data-testid="stSidebar"] {{
					width: auto;
				}}
			}}

			@media (max-width: 640px) {{
				.block-container {{
					padding-top: 0.8rem;
					padding-left: 0.55rem;
					padding-right: 0.55rem;
				}}

				.hero-card {{
					padding: 1rem 0.95rem;
				}}

				.metric-value {{
					font-size: 1.15rem;
				}}

				.metric-note, .section-copy, .footer-note, .analytics-note, .hero-subtitle {{
					font-size: 0.9rem;
					line-height: 1.5;
				}}

				[data-testid="collapsedControl"] {{
					top: 0.45rem;
					left: 0.45rem;
				}}

				.app-footer {{
					font-size: 0.88rem;
				}}
			}}
		</style>
		""",
		unsafe_allow_html=True,
	)


def render_metric(label: str, value: str, note: str) -> None:
	st.markdown(
		f"""
		<div class="metric-card">
			<div class="metric-label">{label}</div>
			<div class="metric-value">{value}</div>
			<div class="metric-note">{note}</div>
		</div>
		""",
		unsafe_allow_html=True,
	)


def confidence_band(confidence: float) -> str:
	if confidence >= 0.80:
		return "High confidence"
	if confidence >= 0.55:
		return "Moderate confidence"
	return "Low confidence"


def render_sidebar() -> dict[str, bool]:
	with st.sidebar:
		if LOGO_PATH.exists():
			st.image(str(LOGO_PATH), use_container_width=True)

		st.markdown("<div class='sidebar-title'>FAMA Dashboard</div>", unsafe_allow_html=True)
		st.markdown(
			"<div class='sidebar-copy'>"
			"Upload one animal photo and receive an instant screening result with practical next steps."
			"</div>",
			unsafe_allow_html=True,
		)

		st.markdown("<div class='sidebar-title'>Quick Features</div>", unsafe_allow_html=True)
		st.markdown(
			"<div class='sidebar-panel sidebar-copy'>"
			"- Live prediction result<br/>"
			"- Confidence analytics<br/>"
			"- Action guidance"
			"</div>",
			unsafe_allow_html=True,
		)

		st.markdown("<div class='sidebar-title'>What You Need</div>", unsafe_allow_html=True)
		st.markdown(
			"<div class='sidebar-panel sidebar-copy'>"
			"- Clear, well-lit image<br/>"
			"- One animal per photo<br/>"
			"- Visible affected area"
			"</div>",
			unsafe_allow_html=True,
		)

		st.markdown("<div class='sidebar-title'>Show on Dashboard</div>", unsafe_allow_html=True)
		show_tips = st.checkbox("Image tips", value=True)
		show_analytics = st.checkbox("Analytics section", value=True)

	return {"show_tips": show_tips, "show_analytics": show_analytics}


def render_header() -> None:
	st.markdown('<div class="hero-card">', unsafe_allow_html=True)
	st.markdown('<div class="eyebrow">Farm Animal Health Monitor</div>', unsafe_allow_html=True)
	st.markdown(
		"<h1 class='hero-title'>Fast livestock disease screening from one photo.</h1>",
		unsafe_allow_html=True,
	)
	st.markdown(
		"<div class='hero-subtitle'>"
		"Upload a clear image and get a likely condition, confidence level, and practical guidance you can use right away. "
		"This dashboard is designed to work smoothly across phones, tablets, and laptops."
		"</div>",
		unsafe_allow_html=True,
	)
	st.markdown("</div>", unsafe_allow_html=True)


def main() -> None:
	inject_styles()
	ui_options = render_sidebar()
	render_header()
	prediction_data: dict | None = None

	st.write("")

	metric_cols = st.columns(3)
	with metric_cols[0]:
		render_metric("Animals", "Cow | Goat | Pig", "Built for common farm livestock")
	with metric_cols[1]:
		render_metric("Conditions", f"{len(CLASS_NAMES)} classes", "Healthy and skin-related conditions")
	with metric_cols[2]:
		render_metric("Image formats", "JPG | JPEG | PNG", "Use a sharp, well-lit close photo")

	st.write("")

	upload_col, result_col = st.columns([0.95, 1.05], gap="large")

	with upload_col:
		with st.container(border=True):
			st.markdown("<div class='section-title'>Upload an animal photo</div>", unsafe_allow_html=True)
			st.markdown(
				"<div class='section-copy'>Use one animal per image. Keep the affected area visible and avoid heavy blur or low light for better results.</div>",
				unsafe_allow_html=True,
			)
			st.markdown(
				"<div class='footer-note'><strong>Supported animals:</strong> cow, goat, and pig only. Other animals or objects may be rejected.</div>",
				unsafe_allow_html=True,
			)
			uploaded_file = st.file_uploader(
				"Choose an animal image",
				type=["jpg", "jpeg", "png"],
				label_visibility="collapsed",
			)

			if ui_options["show_tips"]:
				st.markdown("<div class='section-title' style='margin-top: 0.8rem;'>Best image tips</div>", unsafe_allow_html=True)
				st.markdown(
					"<div class='footer-note'>"
					"- Keep the animal centered.<br/>"
					"- Capture skin and lesion details clearly.<br/>"
					"- Avoid group photos and strong shadows."
					"</div>",
					unsafe_allow_html=True,
				)

	with result_col:
		with st.container(border=True):
			st.markdown("<div class='section-title'>Prediction results</div>", unsafe_allow_html=True)

			if uploaded_file is None:
				st.info("Upload an image to view diagnosis, confidence level, and action guidance.")
			else:
				image = Image.open(uploaded_file)
				prediction_data = predict_image(image)

				st.image(image, caption="Uploaded image", use_container_width=True)
				confidence_value = prediction_data["confidence"]

				if not prediction_data.get("is_supported", True):
					st.warning(
						"This image does not look like a clear cow, goat, or pig image for this model, or it is too ambiguous to classify reliably. Upload a sharper photo of one supported animal.",
					)
					st.markdown(
						f"<div class='confidence-pill'>Rejected | {confidence_value:.1%} max confidence</div>",
						unsafe_allow_html=True,
					)
					st.info(prediction_data["rejection_reason"])
				else:
					st.markdown(
						f"<div class='prediction-title'>{prediction_data['label']}</div>",
						unsafe_allow_html=True,
					)
					st.markdown(
						"<div class='prediction-label'>Top confidence score</div>",
						unsafe_allow_html=True,
					)

					st.progress(confidence_value)
					st.markdown(
						f"<div class='confidence-pill'>{confidence_value:.1%} confidence | {confidence_band(confidence_value)}</div>",
						unsafe_allow_html=True,
					)

					st.markdown("<div class='section-title' style='margin-top: 1rem;'>Suggested next step</div>", unsafe_allow_html=True)
					st.write(prediction_data["guidance"])

					if "Healthy" in prediction_data["label"] and confidence_value >= 0.70:
						st.success("The model suggests this animal looks healthy. Continue routine monitoring.")
					elif confidence_value < 0.55:
						st.warning("The model is less certain. Try another clear photo and prioritize a professional check.")
					else:
						st.warning("Treat this as an early signal and confirm with a veterinarian before treatment decisions.")

	if (
    prediction_data is not None
    and prediction_data.get("is_supported", True)
    and ui_options["show_analytics"]
):
		top_df = pd.DataFrame(prediction_data["top_predictions"])
		top_df.columns = ["Condition", "Confidence"]
		top_df["Confidence %"] = (top_df["Confidence"] * 100).round(1)

		st.write("")
		with st.container(border=True):
			st.markdown("<div class='section-title'>Model analytics</div>", unsafe_allow_html=True)
			st.markdown(
				"<div class='analytics-note'>Confidence distribution across the top predicted conditions for this image.</div>",
				unsafe_allow_html=True,
			)

			st.bar_chart(top_df.set_index("Condition")["Confidence"])

			a1, a2, a3 = st.columns(3)
			with a1:
				render_metric(
					"Top confidence",
					f"{top_df.loc[0, 'Confidence %']:.1f}%",
					"How sure the model is about the best match",
				)
			with a2:
				margin = top_df.loc[0, "Confidence %"] - top_df.loc[1, "Confidence %"]
				render_metric(
					"Confidence gap",
					f"{margin:.1f}%",
					"Higher gap means clearer separation",
				)
			with a3:
				band = confidence_band(float(top_df.loc[0, "Confidence"]))
				render_metric(
					"Reliability band",
					band,
					"Use this to judge caution before action",
				)

			table_df = top_df[["Condition", "Confidence %"]].copy()
			table_df["Confidence %"] = table_df["Confidence %"].map(lambda value: f"{value:.1f}%")
			st.dataframe(table_df, use_container_width=True, hide_index=True)

	st.markdown(
		"""
		<div class="info-card" style="padding: 1.15rem;">
			<div class='section-title'><span class='disclaimer-mark'>!</span>Important note</div>
			<div class='footer-note'>
				This tool is for early screening support. It should not replace clinical diagnosis or treatment planning.
				When symptoms are serious, contagious, or rapidly changing, contact a veterinarian immediately.
			</div>
		</div>
		""",
		unsafe_allow_html=True,
	)


if __name__ == "__main__":
	main()
