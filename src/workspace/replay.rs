//! Replay: the bar, its timeline, and starting, stepping and stopping it.

use super::ChartWorkspace;
use super::chart::Chart;
use crate::host::paper::PaperHost;
use crate::i18n::tr;
use crate::model::paper::PaperTradingSnapshot;
use crate::model::{
    ClockCommand, ReplayCommand, ReplayEngine, ReplayError, ReplayInterval, ReplaySession,
    ReplaySpeed, ReplayStart, ReplayStatus, ReplayView,
};
use crate::store::SharedStore;
use crate::ui::ReplayGap;
use crate::ui::replay::bar::{self, ReplayBarAction, ReplayBarInput};
use crate::ui::replay::date_sheet::{self, ReplayDateSheetState};
use degenview_market_core::Timeframe;
use degenview_market_core::lock::lock;
use degenview_market_core::market::bucket::Grid;
use eframe::egui;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

/// A tab's open Bar Replay session saved with the local session so restarting the app returns to
/// the same bar (always paused). Device-local: the `tab` table never syncs.
#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
pub struct PersistedReplay {
    /// The chart id the replay stepped through, if it still exists.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub chart_id: Option<u64>,
    pub symbol: String,
    pub start_ms: i64,
    pub current_ms: i64,
    pub interval: ReplayInterval,
    pub speed: ReplaySpeed,
    /// True when the replay had reached the last bar; otherwise restored paused.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub completed: bool,
    /// When the bar the replay stood on ended, kept for aligning across timeframes or missing charts.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub end_ms: Option<i64>,
    /// The timeframe the replay was stepping through.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub timeframe: Option<Timeframe>,
    /// Isolated simulated paper-trading ledger for this Bar Replay session.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub paper: Option<PaperTradingSnapshot>,
}

impl PersistedReplay {
    /// A replay row this build cannot read costs the replay state, not the tab.
    pub(super) fn lenient<'de, D: serde::Deserializer<'de>>(
        deserializer: D,
    ) -> Result<Option<Self>, D::Error> {
        let value = serde_json::Value::deserialize(deserializer)?;
        Ok(serde_json::from_value(value).ok())
    }
}

/// The bars a replay steps through: whose they are and how they are cut.
#[derive(Clone, Copy, Debug)]
pub(super) struct ReplaySource {
    /// `None` once the chart ids no longer mean what they did (another layout was opened).
    chart_id: Option<u64>,
    timeframe: Timeframe,
    grid: Grid,
}

/// The newest open time a bar of `timeframe` can have and be over by `end_ms`.
fn newest_over_by(end_ms: i64, timeframe: Timeframe, grid: Grid) -> i64 {
    let start = grid.bucket_start_ms(timeframe, end_ms);
    if grid.session_end_ms(timeframe, start) <= end_ms {
        grid.next_bucket_start_ms(timeframe, start) - 1
    } else {
        start - 1
    }
}

/// The tab's replay: one clock for every chart, when it last stepped, whether it waits for bars
/// reloaded at a new timeframe, and the date sheet that picks its start.
pub(super) struct ReplayState {
    engine: ReplayEngine,
    last_step: Instant,
    /// The timeframe changed under a replay: its bars are being reloaded, and the replay moves
    /// onto them once they are in.
    rebase: bool,
    /// True while a restored replay waits for the chart's first candle batch to arrive.
    restore_pending: bool,
    /// Saved end timestamp for aligning a restored replay before its source chart is ready.
    restore_end_ms: Option<i64>,
    /// The chart whose bars the replay steps through.
    source: Option<ReplaySource>,
    date_sheet: ReplayDateSheetState,
    /// Isolated in-memory paper-trading host used only while replay is active.
    paper_host: Option<Arc<Mutex<PaperHost>>>,
    /// Last replay bar open_time (and wall-clock send instant) fed to `paper_host`, per chart id.
    last_paper_bars: HashMap<u64, (i64, Instant)>,
    /// Monotonic quote timestamp counter so replay ticks never look outdated or stale.
    quote_ts_seq: i64,
}

impl Default for ReplayState {
    fn default() -> Self {
        Self {
            engine: ReplayEngine::default(),
            last_step: Instant::now(),
            rebase: false,
            restore_pending: false,
            restore_end_ms: None,
            source: None,
            date_sheet: ReplayDateSheetState::default(),
            paper_host: None,
            last_paper_bars: HashMap::new(),
            quote_ts_seq: 0,
        }
    }
}

impl ReplayState {
    pub(super) fn status(&self) -> ReplayStatus {
        self.engine.status
    }

    /// A replay is running (playing, paused or finished): the charts show history up to its
    /// position.
    pub(super) fn is_active(&self) -> bool {
        self.engine.is_active()
    }

    /// The replay bar is up, running or not.
    pub(super) fn is_bar_visible(&self) -> bool {
        self.engine.is_bar_visible()
    }

    /// The user is picking the replay's start on a chart.
    pub(super) fn is_selecting_start(&self) -> bool {
        self.engine.status == ReplayStatus::SelectingStart
    }

    /// A replay runs or its start is being picked: what the charts show is history, so nothing
    /// may act on the live market from them.
    pub(super) fn is_engaged(&self) -> bool {
        self.is_active() || self.is_selecting_start()
    }

    /// The time the charts are cut at: the replay's position while it runs, else none.
    pub(super) fn cut_ms(&self) -> Option<i64> {
        if self.engine.is_active() {
            self.engine.current_ms()
        } else {
            None
        }
    }

    /// Starts the replay at the bar at or before `ms` of `timeline`.
    pub(super) fn start(
        &mut self,
        ms: i64,
        symbol: &str,
        timeline: Vec<i64>,
        source: Option<ReplaySource>,
    ) {
        self.source = source;
        self.rebase = false;
        self.restore_pending = false;
        self.restore_end_ms = None;
        self.last_paper_bars.clear();
        self.engine.start(ms, symbol, timeline);
    }

    /// Stops the replay and clears any pending rebase, restore or isolated paper state.
    pub(super) fn stop(&mut self) {
        self.engine.stop();
        self.rebase = false;
        self.restore_pending = false;
        self.restore_end_ms = None;
        self.source = None;
        self.paper_host = None;
        self.last_paper_bars.clear();
        self.quote_ts_seq = 0;
    }

    /// Returns (lazily creating) the isolated in-memory paper host for this tab's replay session.
    pub(super) fn ensure_paper_host(&mut self, store: &SharedStore) -> Arc<Mutex<PaperHost>> {
        if let Some(host) = &self.paper_host {
            return Arc::clone(host);
        }
        let host = Arc::new(Mutex::new(PaperHost::in_memory_replay(
            Arc::clone(store),
            None,
        )));
        self.paper_host = Some(Arc::clone(&host));
        host
    }

    pub(super) fn is_restore_pending(&self) -> bool {
        self.restore_pending
    }

    pub(super) fn last_paper_bar(&self, chart_id: u64) -> Option<(i64, Instant)> {
        self.last_paper_bars.get(&chart_id).copied()
    }

    pub(super) fn record_paper_bar(&mut self, chart_id: u64, bar_open_ms: i64, sent_at: Instant) {
        self.last_paper_bars.insert(chart_id, (bar_open_ms, sent_at));
    }

    pub(super) fn next_quote_ts(&mut self) -> i64 {
        let ts = crate::clock::now_ms().max(self.quote_ts_seq + 1);
        self.quote_ts_seq = ts;
        ts
    }

    /// Serializes an active replay session so restarting restores it paused on the same bar.
    pub(super) fn persisted(&self) -> Option<PersistedReplay> {
        if !self.is_active() {
            return None;
        }
        let session = self.engine.session.as_ref()?;
        Some(PersistedReplay {
            chart_id: self.source.and_then(|source| source.chart_id),
            symbol: session.symbol.clone(),
            start_ms: session.start_ms,
            current_ms: session.current_ms,
            interval: session.interval,
            speed: session.speed,
            completed: self.engine.status == ReplayStatus::Completed,
            end_ms: self.end_ms().or(self.restore_end_ms),
            timeframe: self.source.map(|source| source.timeframe),
            paper: self
                .paper_host
                .as_ref()
                .map(|host| lock(host).persisted_snapshot()),
        })
    }

    /// Restores a saved replay session as paused (or completed) and waits for bars to load before
    /// rebasing onto the timeline.
    pub(super) fn restore(
        &mut self,
        saved: PersistedReplay,
        charts: &[Chart],
        shared: Timeframe,
        store: &SharedStore,
    ) {
        if !charts.iter().any(Chart::is_market) {
            return;
        }
        let source_chart = saved
            .chart_id
            .and_then(|id| charts.iter().find(|chart| chart.id == id && chart.is_market()));
        self.source = source_chart.map(|chart| ReplaySource {
            chart_id: Some(chart.id),
            timeframe: saved.timeframe.unwrap_or_else(|| chart.timeframe_in(shared)),
            grid: chart.grid(),
        });
        let status = if saved.completed {
            ReplayStatus::Completed
        } else {
            ReplayStatus::Paused
        };
        self.engine.status = status;
        self.engine.timeline.clear();
        self.engine.session = Some(ReplaySession {
            status,
            symbol: saved.symbol,
            start_ms: saved.start_ms,
            current_ms: saved.current_ms,
            bar_index: 0,
            interval: saved.interval,
            speed: saved.speed,
        });
        self.paper_host = saved.paper.map(|snapshot| {
            Arc::new(Mutex::new(PaperHost::in_memory_replay(
                Arc::clone(store),
                Some(snapshot),
            )))
        });
        self.last_paper_bars.clear();
        self.quote_ts_seq = 0;
        self.rebase = true;
        self.restore_pending = true;
        self.restore_end_ms = saved.end_ms;
        self.last_step = Instant::now();
    }

    /// The moment the replay has reached: when the bar it is on is over, on the market whose
    /// bars it steps through.
    pub(super) fn end_ms(&self) -> Option<i64> {
        let ms = self.cut_ms()?;
        self.source
            .map(|source| source.grid.session_end_ms(source.timeframe, ms))
            .or(self.restore_end_ms)
    }

    /// The newest open time `chart` may show. On the chart the replay steps through that is
    /// [`Self::cut_ms`]; on every other, the bars that are over by [`Self::end_ms`], by the
    /// boundaries the chart's market cuts them on: providers stamp the same day differently, so
    /// even a chart on the same timeframe is not cut by open time.
    pub(super) fn cut_for(&self, chart: &Chart, shared: Timeframe) -> Option<i64> {
        let ms = self.cut_ms()?;
        let grid = chart.grid();
        let cut_as = (chart.timeframe_in(shared), grid);
        match (self.source, self.end_ms()) {
            // The chart stepped through, on the bars it is stepped by.
            (Some(source), _)
                if source.chart_id == Some(chart.id)
                    && (source.timeframe, source.grid) == cut_as =>
            {
                Some(ms)
            }
            (Some(_), Some(end)) => Some(newest_over_by(end, cut_as.0, cut_as.1)),
            _ => Some(ms),
        }
    }

    /// Whether `chart_id` is the chart the replay steps through.
    pub(super) fn steps_through(&self, chart_id: u64) -> bool {
        self.source.and_then(|source| source.chart_id) == Some(chart_id)
    }

    /// Forgets which chart the replay came from: it is gone, or the tab's chart ids were given
    /// out afresh.
    pub(super) fn forget_source_chart(&mut self) {
        if let Some(source) = &mut self.source {
            source.chart_id = None;
        }
    }

    /// Ends picking a start on a chart: back to the replay that was paused, or to the bar.
    pub(super) fn cancel_selection(&mut self) {
        self.engine.cancel_selection();
    }

    /// The date sheet that picks the start is up.
    pub(super) fn is_choosing_date(&self) -> bool {
        self.date_sheet.is_open()
    }

    /// A timeframe changed, on `reloaded` alone or (`None`) on every chart. A replay that has a
    /// session and steps through one of them waits for the new bars and then moves onto them
    /// (`tick_replay`); another chart's change leaves it alone.
    pub(super) fn rebase_on_new_bars(&mut self, reloaded: Option<u64>) {
        let steps_through = match (reloaded, self.source.and_then(|source| source.chart_id)) {
            (Some(reloaded), Some(source)) => reloaded == source,
            _ => true,
        };
        self.rebase |= steps_through && self.engine.session.is_some();
    }

    #[cfg(test)]
    pub(super) fn engine_mut(&mut self) -> &mut ReplayEngine {
        &mut self.engine
    }
}

impl ChartWorkspace {
    /// The timeframe of the bars the replay steps through; the tab's while none runs.
    pub fn replay_timeframe(&self) -> Timeframe {
        match self.replay.source {
            Some(source) if self.replay.engine.session.is_some() => source.timeframe,
            _ => self.timeframe(),
        }
    }

    fn replay_source(&self, chart_id: Option<u64>) -> Option<ReplaySource> {
        let chart = self
            .charts
            .iter()
            .find(|chart| Some(chart.id) == chart_id)?;
        Some(ReplaySource {
            chart_id: Some(chart.id),
            timeframe: chart.timeframe_in(self.shared_timeframe),
            grid: chart.grid(),
        })
    }

    /// Tells a chart's card where the replay stands: the newest bar it may show, and the moment
    /// compared markets are cut at.
    pub(super) fn apply_replay_cut(&mut self, index: usize) {
        let chart = &mut self.charts[index];
        let cut = self.replay.cut_for(chart, self.shared_timeframe);
        chart.chart.set_series_cutoff(cut);
        chart.chart.set_replay_end(self.replay.end_ms());
        let gap = chart.replay_gap(chart.timeframe_in(self.shared_timeframe), cut);
        chart.chart.set_replay_gap(gap);
    }

    pub(super) fn start_replay_on(
        &mut self,
        chart_id: Option<u64>,
        ms: i64,
        symbol: &str,
        timeline: Vec<i64>,
    ) {
        let source = self.replay_source(chart_id);
        self.replay.start(ms, symbol, timeline, source);
    }

    pub(super) fn restore_replay(&mut self, saved: PersistedReplay) {
        self.replay
            .restore(saved, &self.charts, self.shared_timeframe, &self.store);
        for index in 0..self.charts.len() {
            self.apply_replay_cut(index);
        }
    }

    pub fn replay_view(&self) -> ReplayView {
        self.replay.engine.view(self.replay.rebase)
    }

    /// Runs a command of the replay clock for an agent, through the engine the replay bar drives.
    pub fn replay_command(&mut self, command: ReplayCommand) -> Result<ReplayView, ReplayError> {
        let view = self.run_replay_command(command);
        // The tab may not be on screen, and a snapshot of it reads what its cards were told.
        for index in 0..self.charts.len() {
            self.apply_replay_cut(index);
        }
        view
    }

    fn run_replay_command(&mut self, command: ReplayCommand) -> Result<ReplayView, ReplayError> {
        if let ReplayCommand::Start { chart_id, at } = command {
            let mut previous_focus = None;
            if let Some(chart_id) = chart_id {
                if !self
                    .charts
                    .iter()
                    .any(|chart| chart.id == chart_id && chart.is_market())
                {
                    return Err(ReplayError::NoSuchChart);
                }
                previous_focus = Some(self.focused);
                self.focus_chart(chart_id);
            }
            let (symbol, timeline) = self.focused_chart_data();
            let Some(first) = timeline.first().copied() else {
                // A refused start leaves the user's chart where it was.
                if let Some(previous) = previous_focus {
                    self.focused = previous;
                }
                return Err(ReplayError::NoCandles);
            };
            let requested = match at {
                ReplayStart::First => first,
                ReplayStart::At(time) => time,
            };
            self.start_replay_on(self.resolved_focused_id(), requested, &symbol, timeline);
            self.replay.rebase = false;
            self.replay.last_step = Instant::now();
            return Ok(self.replay_view());
        }
        let clock = match command {
            ReplayCommand::Start { .. } => unreachable!("handled above"),
            ReplayCommand::Play => ClockCommand::Play,
            ReplayCommand::Pause => ClockCommand::Pause,
            ReplayCommand::StepForward(steps) => ClockCommand::StepForward(steps),
            ReplayCommand::StepBack(steps) => ClockCommand::StepBack(steps),
            ReplayCommand::Restart => ClockCommand::Restart,
            ReplayCommand::Seek(time) => ClockCommand::Seek(time),
            ReplayCommand::SetSpeed(speed) => ClockCommand::SetSpeed(speed),
            ReplayCommand::Stop => ClockCommand::Stop,
        };
        if !self.replay.engine.apply(clock) {
            return Err(ReplayError::NotRunning);
        }
        if clock == ClockCommand::Stop {
            self.replay.stop();
        } else if clock == ClockCommand::Play {
            self.replay.last_step = Instant::now();
        }
        Ok(self.replay_view())
    }

    /// Timeline the replay bar builds from the focused chart's candle opens.
    pub(super) fn replay_timeline(&self) -> Vec<i64> {
        self.resolved_focused_id()
            .and_then(|id| self.charts.iter().find(|chart| chart.id == id))
            .map(|chart| chart.candles.iter().map(|kline| kline.open_time).collect())
            .unwrap_or_default()
    }

    pub(super) fn toggle_replay(&mut self) {
        if self.replay.engine.is_bar_visible() {
            self.replay.stop();
        } else {
            self.replay.engine.open();
        }
    }

    /// After a timeframe change: once the chart the replay steps through has its new bars, back
    /// to the moment the replay had reached, the replay moves onto them: to the last that was
    /// over by then (candles cut at the old timeframe's cursor would otherwise hide a chart
    /// whose bars begin later, and the old open time can be a moment already past or still to
    /// come on bars of another length). A source chart that is gone is replaced by the focused
    /// one.
    fn finish_replay_rebase(&mut self) {
        let source = self.replay.source;
        let chart = source
            .and_then(|source| source.chart_id)
            .and_then(|id| self.charts.iter().find(|chart| chart.id == id))
            .or_else(|| self.focused_market_chart())
            .or_else(|| self.charts.iter().find(|chart| chart.is_market()));
        let Some(chart) = chart else {
            self.replay.rebase = false;
            self.replay.restore_pending = false;
            self.replay.restore_end_ms = None;
            return;
        };
        if chart.loading || (self.replay.restore_pending && chart.candles.is_empty()) {
            return;
        }
        let chart_id = chart.id;
        let timeframe = chart.timeframe_in(self.shared_timeframe);
        let grid = chart.grid();
        let current_ms = self.replay.engine.session.as_ref().map(|s| s.current_ms);
        // On a restored replay whose source chart, timeframe and grid match, keep the exact bar
        // open time; otherwise align via the moment the bar ended.
        let target = if self.replay.restore_pending
            && source.is_some_and(|s| {
                s.chart_id == Some(chart_id) && s.timeframe == timeframe && s.grid == grid
            }) {
            current_ms
        } else {
            let over = current_ms
                .zip(source)
                .map(|(ms, source)| source.grid.session_end_ms(source.timeframe, ms))
                .or(self.replay.restore_end_ms);
            over.map(|over| newest_over_by(over, timeframe, grid))
        };
        // A reload brings the newest candles only: wait for the older ones to reach the moment,
        // or the replay would be carried forward to where they begin.
        if chart.replay_gap(timeframe, target) == Some(ReplayGap::Loading) {
            return;
        }
        let symbol = chart.symbol.clone();
        let timeline: Vec<i64> = chart.candles.iter().map(|kline| kline.open_time).collect();
        self.replay.rebase = false;
        self.replay.restore_pending = false;
        self.replay.restore_end_ms = None;
        self.replay.source = self.replay_source(Some(chart_id));
        if timeline.is_empty() {
            self.replay.stop();
            self.say(
                tr!(
                    "Replay stopped: no {timeframe} history to replay.",
                    timeframe = timeframe.label()
                ),
                true,
            );
            return;
        }
        let covered = match target {
            Some(target) => self.replay.engine.rebase_at(timeline, target),
            None => self.replay.engine.rebase(timeline),
        };
        if let Some(session) = &mut self.replay.engine.session {
            session.symbol = symbol;
        }
        if !covered {
            self.say(
                tr!(
                    "{timeframe} history starts after the replay position, so the replay moved to its first bar.",
                    timeframe = timeframe.label()
                ),
                false,
            );
        }
        self.replay.last_step = Instant::now();
    }

    pub(super) fn tick_replay(&mut self) {
        if self.replay.rebase {
            if self.replay.engine.session.is_none() {
                self.replay.rebase = false;
                self.replay.restore_pending = false;
                self.replay.restore_end_ms = None;
            } else {
                self.finish_replay_rebase();
            }
        }
        if self.replay.rebase || self.replay.engine.status != ReplayStatus::Playing {
            return;
        }
        let delay = self
            .replay
            .engine
            .session
            .as_ref()
            .map_or(1_000, |session| session.speed.delay_ms());
        if self.replay.last_step.elapsed() >= Duration::from_millis(delay) {
            self.replay.last_step = Instant::now();
            self.replay.engine.step_forward();
        }
    }

    pub(super) fn focused_chart_data(&self) -> (String, Vec<i64>) {
        self.resolved_focused_id()
            .and_then(|id| self.charts.iter().find(|chart| chart.id == id))
            .map(|chart| {
                (
                    chart.symbol.clone(),
                    chart.candles.iter().map(|kline| kline.open_time).collect(),
                )
            })
            .unwrap_or_default()
    }

    fn start_replay_first(&mut self) {
        let (symbol, timeline) = self.focused_chart_data();
        if let Some(first) = timeline.first().copied() {
            self.start_replay_on(self.resolved_focused_id(), first, &symbol, timeline);
        }
    }

    fn start_replay_random(&mut self) {
        let (symbol, timeline) = self.focused_chart_data();
        if timeline.is_empty() {
            return;
        }
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.subsec_nanos() as usize)
            .unwrap_or(0);
        // Leave the final fifth available to play through, as the Swift replay picker does.
        let eligible = ((timeline.len() as f64) * 0.8).ceil().max(1.0) as usize;
        let index = nanos % eligible;
        let picked = timeline[index];
        self.start_replay_on(self.resolved_focused_id(), picked, &symbol, timeline);
    }

    /// The date sheet over the window, while it is open; a chosen date starts the replay there.
    pub(super) fn show_replay_date_sheet(&mut self, ctx: &egui::Context) {
        if !self.replay.date_sheet.is_open() {
            return;
        }
        let timeline = self.replay_timeline();
        if let Some(date_sheet::ReplayDateSheetResult::Start(ms)) =
            date_sheet::show(ctx, &mut self.replay.date_sheet, &timeline)
        {
            let (symbol, timeline) = self.focused_chart_data();
            self.start_replay_on(self.resolved_focused_id(), ms, &symbol, timeline);
        }
    }

    pub(super) fn show_replay_bar(&mut self, ui: &mut egui::Ui) {
        let available = [ReplayInterval::Automatic, ReplayInterval::ChartBar];
        let input = ReplayBarInput {
            engine: &self.replay.engine,
            is_preparing: self.replay.rebase,
            notice: None,
            resolved_interval: None,
            available_intervals: &available,
        };
        let actions = bar::show(ui, &input);
        self.apply_replay_actions(actions);
    }

    fn apply_replay_actions(&mut self, actions: Vec<ReplayBarAction>) {
        for action in actions {
            match action {
                ReplayBarAction::SelectOnChart => self.replay.engine.begin_selecting(),
                ReplayBarAction::CancelSelection => self.replay.engine.cancel_selection(),
                ReplayBarAction::ReturnToLive => self.replay.stop(),
                ReplayBarAction::ChangeStart => self.replay.engine.begin_selecting(),
                ReplayBarAction::Restart => self.replay.engine.restart(),
                ReplayBarAction::StepBack => {
                    self.replay.engine.step_backward();
                }
                ReplayBarAction::StepForward => {
                    self.replay.engine.step_forward();
                }
                ReplayBarAction::TogglePlayback => {
                    if self.replay.engine.status == ReplayStatus::Playing {
                        self.replay.engine.pause();
                    } else {
                        self.replay.engine.play();
                    }
                }
                ReplayBarAction::Seek(fraction) => self.replay.engine.seek(fraction),
                ReplayBarAction::SetSpeed(speed) => self.replay.engine.set_speed(speed),
                ReplayBarAction::SetInterval(interval) => self.replay.engine.set_interval(interval),
                ReplayBarAction::FirstBar => self.start_replay_first(),
                ReplayBarAction::RandomBar => self.start_replay_random(),
                ReplayBarAction::ChooseDate => {
                    let timeline = self.replay_timeline();
                    self.replay.date_sheet.open(&timeline);
                }
                ReplayBarAction::DismissNotice => {}
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::workspace::test_support::{candle, empty_workspace};
    use degenview_market_core::{DataSource, InstrumentId};

    fn rig() -> (ChartWorkspace, u64) {
        let ctx = egui::Context::default();
        let mut workspace = empty_workspace(9);
        let chart_id = workspace
            .add_chart_for(&InstrumentId::new(DataSource::Binance, "BTCUSDT"), &ctx)
            .chart_id;
        workspace
            .charts
            .iter_mut()
            .find(|chart| chart.id == chart_id)
            .unwrap()
            .candles = (0..10)
            .map(|n| candle(1_000 + n * 100, 100.0 + n as f64))
            .collect();
        (workspace, chart_id)
    }

    #[test]
    fn an_agent_starts_steps_seeks_and_stops_the_replay() {
        let (mut workspace, chart_id) = rig();
        assert_eq!(workspace.replay_view().status, ReplayStatus::Inactive);
        assert_eq!(
            workspace.replay_command(ReplayCommand::Play),
            Err(ReplayError::NotRunning)
        );

        let view = workspace
            .replay_command(ReplayCommand::Start {
                chart_id: Some(chart_id),
                at: ReplayStart::At(1_250),
            })
            .unwrap();
        assert_eq!(view.status, ReplayStatus::Paused);
        assert_eq!(view.bar_index, Some(2), "the bar at or before the time");
        assert_eq!(view.current_ms, Some(1_200));
        assert_eq!(view.bars_total, 10);
        assert_eq!(view.symbol.as_deref(), Some("BTCUSDT"));

        let view = workspace
            .replay_command(ReplayCommand::StepForward(3))
            .unwrap();
        assert_eq!(view.bar_index, Some(5));
        let view = workspace
            .replay_command(ReplayCommand::StepBack(2))
            .unwrap();
        assert_eq!(view.bar_index, Some(3));
        // Stepping stops at the end rather than running past it.
        let view = workspace
            .replay_command(ReplayCommand::StepForward(500))
            .unwrap();
        assert_eq!(view.bar_index, Some(9));
        assert_eq!(view.status, ReplayStatus::Completed);

        let view = workspace
            .replay_command(ReplayCommand::Seek(1_410))
            .unwrap();
        assert_eq!(view.bar_index, Some(4));
        assert_eq!(view.status, ReplayStatus::Paused);
        let view = workspace.replay_command(ReplayCommand::Restart).unwrap();
        assert_eq!(
            view.bar_index,
            Some(2),
            "back to the chosen start, not the first bar"
        );

        let view = workspace
            .replay_command(ReplayCommand::SetSpeed(ReplaySpeed::Ten))
            .unwrap();
        assert_eq!(view.speed, Some(ReplaySpeed::Ten));
        let view = workspace.replay_command(ReplayCommand::Play).unwrap();
        assert_eq!(view.status, ReplayStatus::Playing);
        let view = workspace.replay_command(ReplayCommand::Pause).unwrap();
        assert_eq!(view.status, ReplayStatus::Paused);

        let view = workspace.replay_command(ReplayCommand::Stop).unwrap();
        assert_eq!(view.status, ReplayStatus::Inactive);
        assert_eq!(view.current_ms, None);
    }

    #[test]
    fn a_replay_needs_a_real_chart_with_candles_and_cuts_what_the_tools_read() {
        let (mut workspace, chart_id) = rig();
        assert_eq!(
            workspace.replay_command(ReplayCommand::Start {
                chart_id: Some(999),
                at: ReplayStart::First
            }),
            Err(ReplayError::NoSuchChart)
        );
        workspace
            .charts
            .iter_mut()
            .find(|chart| chart.id == chart_id)
            .unwrap()
            .candles
            .clear();
        assert_eq!(
            workspace.replay_command(ReplayCommand::Start {
                chart_id: None,
                at: ReplayStart::First
            }),
            Err(ReplayError::NoCandles)
        );
        assert_eq!(workspace.replay_view().status, ReplayStatus::Inactive);

        let (mut workspace, chart_id) = rig();
        workspace
            .replay_command(ReplayCommand::Start {
                chart_id: None,
                at: ReplayStart::At(1_300),
            })
            .unwrap();
        // The candle tools read what the replay shows: nothing after its position.
        let data = workspace.chart_data(chart_id).unwrap();
        assert_eq!(data.replay_ms, Some(1_300));
        assert_eq!(data.candles.last().map(|bar| bar.open_time), Some(1_300));
    }

    #[test]
    fn a_refused_start_leaves_the_focused_chart_alone() {
        let ctx = egui::Context::default();
        let (mut workspace, first) = rig();
        let second = workspace
            .add_chart_for(&InstrumentId::new(DataSource::Binance, "ETHUSDT"), &ctx)
            .chart_id;
        workspace.focus_chart(first);
        assert_eq!(workspace.focused, Some(first));
        // The second chart has no candles yet (it is still loading).
        assert_eq!(
            workspace.replay_command(ReplayCommand::Start {
                chart_id: Some(second),
                at: ReplayStart::First
            }),
            Err(ReplayError::NoCandles)
        );
        assert_eq!(workspace.focused, Some(first), "focus is not moved");
        assert_eq!(workspace.replay_view().status, ReplayStatus::Inactive);
        // A start that works does move it.
        workspace
            .charts
            .iter_mut()
            .find(|chart| chart.id == second)
            .unwrap()
            .candles = (0..5).map(|n| candle(1_000 + n * 100, 10.0)).collect();
        workspace
            .replay_command(ReplayCommand::Start {
                chart_id: Some(second),
                at: ReplayStart::First,
            })
            .unwrap();
        assert_eq!(workspace.focused, Some(second));
    }

    #[test]
    fn a_replay_session_survives_restart_paused_and_waits_for_candles() {
        let ctx = egui::Context::default();
        let step = 3_600_000_i64;
        let (mut workspace, chart_id) = rig();
        workspace
            .charts
            .iter_mut()
            .find(|chart| chart.id == chart_id)
            .unwrap()
            .candles = (10..20)
            .map(|n| candle(n * step, 100.0 + n as f64))
            .collect();
        workspace
            .replay_command(ReplayCommand::Start {
                chart_id: Some(chart_id),
                at: ReplayStart::At(12 * step),
            })
            .unwrap();
        workspace
            .replay_command(ReplayCommand::StepForward(2))
            .unwrap();
        workspace
            .replay_command(ReplayCommand::SetSpeed(ReplaySpeed::Ten))
            .unwrap();
        workspace.replay_command(ReplayCommand::Play).unwrap();

        let saved = workspace.persisted();
        let replay = saved.replay.as_ref().expect("replay persisted");
        assert_eq!(replay.chart_id, Some(chart_id));
        assert_eq!(replay.start_ms, 12 * step);
        assert_eq!(replay.current_ms, 14 * step);
        assert_eq!(replay.speed, ReplaySpeed::Ten);
        assert!(!replay.completed);

        let encoded = serde_json::to_string(&saved).expect("encode");
        let decoded: crate::workspace::PersistedWorkspace =
            serde_json::from_str(&encoded).expect("decode");
        let mut restored = ChartWorkspace::restored(
            decoded,
            workspace.watchlist.clone(),
            workspace.quote_book.clone(),
            workspace.quote_coordinator.clone(),
            workspace.store.clone(),
            &ctx,
        );
        // Before candles arrive, the replay stays paused at the saved cursor instead of stopping.
        assert_eq!(restored.replay.status(), ReplayStatus::Paused);
        assert_eq!(restored.replay.cut_ms(), Some(14 * step));
        restored.tick_replay();
        assert_eq!(restored.replay.status(), ReplayStatus::Paused);
        assert_eq!(restored.replay.cut_ms(), Some(14 * step));
        assert!(restored.replay.restore_pending);
        assert_eq!(restored.persisted().replay, saved.replay);

        // Once candles arrive, the replay rebases onto them and keeps start_ms, speed, and pause.
        let chart = restored
            .charts
            .iter_mut()
            .find(|chart| chart.id == chart_id)
            .unwrap();
        chart.candles = (10..20)
            .map(|n| candle(n * step, 100.0 + n as f64))
            .collect();
        chart.loading = false;
        restored.tick_replay();
        let view = restored.replay_view();
        assert_eq!(view.status, ReplayStatus::Paused);
        assert_eq!(view.start_ms, Some(12 * step));
        assert_eq!(view.current_ms, Some(14 * step));
        assert_eq!(view.bar_index, Some(4));
        assert_eq!(view.speed, Some(ReplaySpeed::Ten));
        assert!(!view.preparing);
        assert!(!restored.replay.restore_pending);

        // Stopping clears persistence completely.
        restored.replay_command(ReplayCommand::Stop).unwrap();
        assert_eq!(restored.persisted().replay, None);
    }

    #[test]
    fn corrupt_or_missing_replay_state_does_not_break_tab_restore() {
        let (workspace, _) = rig();
        let mut json = serde_json::to_value(workspace.persisted()).expect("value");
        assert!(json.get("replay").is_none(), "no replay writes no key");
        json["replay"] = serde_json::json!({"bad": true});
        let decoded: crate::workspace::PersistedWorkspace =
            serde_json::from_value(json).expect("corrupt replay dropped cleanly");
        assert_eq!(decoded.replay, None);
    }

    #[test]
    fn replay_paper_trading_is_isolated_fills_on_wicks_and_persists() {
        use crate::model::paper::{
            PaperOrderRequest, PaperOrderSide, PaperOrderType, PaperTimeInForce,
        };

        let ctx = egui::Context::default();
        let step = 3_600_000_i64;
        let (mut workspace, chart_id) = rig();
        let mut bars: Vec<_> = (10..20)
            .map(|n| candle(n * step, 100.0 + (n - 10) as f64))
            .collect();
        // Bar 15 dips to 103, wicks up to 108 (hitting TP 107), and closes at 105.
        bars[5].open = 104.0;
        bars[5].low = 103.0;
        bars[5].high = 108.0;
        bars[5].close = 105.0;
        let chart = workspace
            .charts
            .iter_mut()
            .find(|chart| chart.id == chart_id)
            .unwrap();
        chart.candles = bars.clone();
        chart.loading = false;

        workspace
            .replay_command(ReplayCommand::Start {
                chart_id: Some(chart_id),
                at: ReplayStart::At(14 * step),
            })
            .unwrap();

        // A live paper host must not be modified or fed during replay.
        let mut live_paper = PaperHost::load(workspace.store.clone());
        workspace.sync_paper_quotes(&mut live_paper);
        assert!(live_paper.snapshot().accounts.is_empty());
        assert!(live_paper.snapshot().orders.is_empty());

        // The isolated replay host starts with a fresh "Replay Paper" account.
        let replay_paper = workspace.replay.ensure_paper_host(&workspace.store);
        {
            let mut host = lock(&replay_paper);
            workspace.sync_paper_quotes(&mut host);
            let account_id = host.snapshot().selected_account_id.expect("replay account");
            assert_eq!(host.snapshot().accounts[0].name, "Replay Paper");
            let instrument = ChartWorkspace::paper_instrument(
                workspace
                    .charts
                    .iter()
                    .find(|chart| chart.id == chart_id)
                    .unwrap(),
            );
            host.submit(PaperOrderRequest {
                account_id,
                instrument,
                side: PaperOrderSide::Buy,
                kind: PaperOrderType::Market,
                quantity: 1.0,
                limit_price: None,
                stop_price: None,
                time_in_force: PaperTimeInForce::GoodTilCanceled,
                take_profit: Some(107.0),
                stop_loss: Some(100.0),
            })
            .expect("market buy with TP/SL accepted");
            // Filled strictly at bar 14's close (104.0), with no lookahead to bar 15.
            assert_eq!(host.snapshot().positions.len(), 1);
            assert_eq!(host.snapshot().fills[0].price, 104.0);
            assert!(host.snapshot().closed_trades.is_empty());
        }

        // Stepping into bar 15 sweeps O->L->H->C and hits TP 107.0 on the wick.
        workspace
            .replay_command(ReplayCommand::StepForward(1))
            .unwrap();
        {
            let mut host = lock(&replay_paper);
            workspace.sync_paper_quotes(&mut host);
            assert!(host.snapshot().positions.is_empty(), "TP closed position");
            assert_eq!(host.snapshot().closed_trades.len(), 1);
            // Engine applies better_price (executable.max(limit)) on the wick high (108.0).
            assert_eq!(host.snapshot().closed_trades[0].exit_price, 108.0);
            assert_eq!(host.snapshot().closed_trades[0].gross_pnl, 4.0);
        }

        // Replay paper history persists inside PersistedWorkspace while live SQLite stays empty.
        let saved = workspace.persisted();
        assert!(saved.replay.as_ref().and_then(|r| r.paper.as_ref()).is_some());
        let encoded = serde_json::to_string(&saved).expect("encode");
        let decoded: crate::workspace::PersistedWorkspace =
            serde_json::from_str(&encoded).expect("decode");
        let mut restored = ChartWorkspace::restored(
            decoded,
            workspace.watchlist.clone(),
            workspace.quote_book.clone(),
            workspace.quote_coordinator.clone(),
            workspace.store.clone(),
            &ctx,
        );
        let restored_paper = restored.replay.ensure_paper_host(&restored.store);
        assert_eq!(lock(&restored_paper).snapshot().closed_trades.len(), 1);
        assert_eq!(
            lock(&restored_paper).snapshot().closed_trades[0].gross_pnl,
            4.0
        );

        let live_check = PaperHost::load(workspace.store.clone());
        assert!(live_check.snapshot().accounts.is_empty());
        assert!(live_check.snapshot().closed_trades.is_empty());

        // Stopping replay clears the isolated paper host and persistence.
        restored.replay_command(ReplayCommand::Stop).unwrap();
        assert!(restored.replay.paper_host.is_none());
        assert_eq!(restored.persisted().replay, None);
    }
}
