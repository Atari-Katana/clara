mod runtime;
mod ui;

use std::sync::Arc;

use clara_soul::profiling::{activate_profile_session, ProfilingOptions};
use gpui::{
    App, Application, Bounds, Focusable, KeyBinding, TitlebarOptions, WindowBounds, WindowOptions,
    prelude::*, px, size,
};

use runtime::config::parse_gui_args;
use runtime::engine::ClaraRuntime;
use ui::app::{ClaraApp, NewSession, QuitApp};
use ui::text_input::bind_text_input_keys;

fn main() {
    let raw_args: Vec<String> = std::env::args().skip(1).collect();
    let launch = match parse_gui_args(&raw_args) {
        Ok(cfg) => cfg,
        Err(err) => {
            eprintln!("clara-gui argument error: {err}");
            std::process::exit(2);
        }
    };

    let mut profile_session = launch
        .profile_out
        .clone()
        .map(|dir| ProfilingOptions::new(dir, "clara_gui"))
        .or_else(|| ProfilingOptions::from_env("clara_gui"))
        .map(activate_profile_session);

    let runtime = match ClaraRuntime::open(launch) {
        Ok(rt) => Arc::new(rt),
        Err(err) => {
            eprintln!("Failed to initialize Clara desktop runtime: {err}");
            if let Some(ref mut sess) = profile_session {
                let _ = sess.flush_and_finish();
            }
            std::process::exit(1);
        }
    };

    let rt_for_ui = Arc::clone(&runtime);
    Application::new().run(move |cx: &mut App| {
        bind_text_input_keys(cx);
        cx.bind_keys([
            KeyBinding::new("ctrl-n", NewSession, None),
            KeyBinding::new("cmd-n", NewSession, None),
            KeyBinding::new("ctrl-q", QuitApp, None),
            KeyBinding::new("cmd-q", QuitApp, None),
        ]);

        let bounds = Bounds::centered(None, size(px(1280.0), px(820.0)), cx);
        let window = cx
            .open_window(
                WindowOptions {
                    window_bounds: Some(WindowBounds::Windowed(bounds)),
                    titlebar: Some(TitlebarOptions {
                        title: Some("Clara — Companion & Reasoning Workspace".into()),
                        ..Default::default()
                    }),
                    focus: true,
                    ..Default::default()
                },
                |_, cx| {
                    let rt = Arc::clone(&rt_for_ui);
                    cx.new(|cx| ClaraApp::new(rt, cx))
                },
            )
            .expect("failed to open Clara desktop window");

        let _ = window.update(cx, |view, window, cx| {
            let input_focus = view.chat_input.focus_handle(cx);
            window.focus(&input_focus);
            cx.activate(true);
        });
    });

    if let Some(ref mut sess) = profile_session
        && let Err(err) = sess.flush_and_finish()
    {
        eprintln!("Warning: failed to flush GUI profiling session: {err}");
    }
}
