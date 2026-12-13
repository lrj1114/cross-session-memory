"""Continuous replay and stalled-ingestion acceptance through the original portal.

Run without another client changing the shared replay branch. Unlike timestamp
seek tests, this advances the real video continuously at 4x past its first minute.
The fault cases interrupt only the browser's advance requests; they do not alter
the service, historical baseline, or live-input database.
"""
import argparse
import json
from pathlib import Path
import time

from selenium import webdriver
from selenium.webdriver.common.by import By
from selenium.webdriver.firefox.options import Options
from selenium.webdriver.firefox.service import Service
from selenium.webdriver.support.ui import Select, WebDriverWait


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--url', default='http://127.0.0.1:8766/#online')
    parser.add_argument('--output', default='artifacts/online/browser')
    args = parser.parse_args()
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    options = Options()
    options.binary_location = '/usr/lib/firefox/firefox'
    options.add_argument('-headless')
    driver = webdriver.Firefox(options=options, service=Service(str(
        Path.home()/'.cache/selenium/geckodriver/linux64/0.37.1/geckodriver')))
    wait = WebDriverWait(driver, 120, poll_frequency=.2)
    checks, samples = [], []
    report = {'url': args.url, 'browser': 'Firefox headless', 'passed': checks}

    def check(name, condition):
        assert condition, name
        checks.append(name)

    def metrics():
        return driver.execute_script('''
          const t=window.ONLINE_MEMORY_TEST,v=document.getElementById('video');
          const s=t?.snapshot,r=s?.replay||{};
          return {video_time:v?.currentTime,memory_time:r.time,
            paused:v?.paused,busy:t?.busy,processed_frames:r.processed_frames,
            observations:s?.counts?.observations,events:s?.counts?.events,
            reused_ids:r.reused_entity_ids,created_ids:r.created_entity_ids,
            trajectory_length:r.trajectory?.length,camera:r.camera_position,
            sync_text:document.getElementById('syncState')?.textContent,
            error:!document.getElementById('errorBanner')?.hidden||!document.getElementById('playbackError')?.hidden,
            error_text:document.getElementById('errorText')?.textContent,
            waiting:t?.syncWaiting,failed:t?.failed};
        ''')

    def idle():
        value = metrics()
        return not value['busy'] and abs(value['video_time']-value['memory_time']) < .35

    def reset():
        driver.find_element(By.ID, 'resetButton').click()
        wait.until(lambda _: idle() and metrics()['memory_time'] == 0)

    def pause():
        # The actual control cancels playback intent even if backpressure has
        # already paused the media element before this test samples its state.
        driver.execute_script('if(ONLINE_MEMORY_TEST.playbackWanted||!document.getElementById("video").paused)document.getElementById("playButton").click()')
        wait.until(lambda _: idle())

    def block_advance(commit_response=False):
        driver.execute_script('''
          const commitResponse=arguments[0];
          window.__syncRealFetch=window.fetch;
          window.__syncBlocked=[];
          window.__syncCommitted=[];
          window.fetch=(input,options={})=>{
            if(!String(input).includes('/replay/advance'))
              return window.__syncRealFetch(input,options);
            return new Promise((resolve,reject)=>{
              const pending={input,options,resolve,reject,aborted:false};
              window.__syncBlocked.push(pending);
              options.signal?.addEventListener('abort',()=>{
                pending.aborted=true;
                reject(new DOMException('The operation was aborted.','AbortError'));
              },{once:true});
              if(commitResponse)window.__syncRealFetch(input,options).then(async response=>{
                const data=await response.clone().json();
                window.__syncCommitted.push({target:JSON.parse(options.body).time,data});
                pending.response=response;
              }).catch(reject);
            });
          };
        ''', commit_response)

    def release_advance():
        driver.execute_script('''
          window.fetch=window.__syncRealFetch;
          for(const p of window.__syncBlocked||[]){
            if(!p.aborted){
              if(p.response)p.resolve(p.response);
              else window.__syncRealFetch(p.input,p.options).then(p.resolve,p.reject);
            }
          }
        ''')

    try:
        # Full historical snapshots are intentionally exercised over throttled
        # transport fixtures as well as loopback. Selenium's default 30-second
        # script deadline must not mask the application's bounded request test.
        driver.set_script_timeout(120)
        driver.set_window_size(1600, 1300)
        driver.get(args.url)
        if '#online' in args.url:
            wait.until(lambda _: driver.find_elements(By.NAME, 'results'))
            driver.switch_to.frame(driver.find_element(By.NAME, 'results'))
        wait.until(lambda _: driver.execute_script('return !!window.ONLINE_MEMORY_TEST'))
        wait.until(lambda _: driver.execute_script('return document.getElementById("video").readyState>=2'))
        driver.execute_script('window.__syncErrors=[];window.addEventListener("error",e=>{if(e.message)window.__syncErrors.push(e.message)})')
        reset()
        initial = metrics()
        check('continuous test starts with an empty current-period replay', initial['processed_frames'] <= 1 and not initial['reused_ids'])
        Select(driver.find_element(By.ID, 'speed')).select_by_value('4')
        started = time.monotonic()
        driver.find_element(By.ID, 'playButton').click()
        deadline = started+120
        while time.monotonic() < deadline:
            sample = metrics()
            sample['wall_seconds'] = round(time.monotonic()-started, 3)
            samples.append(sample)
            assert not sample['error'], sample['error_text']
            if sample['video_time'] >= 76:
                break
            time.sleep(.5)
        check('4x video plays continuously beyond 75 seconds without seeking', samples[-1]['video_time'] >= 76)
        pause()
        continuous = metrics()
        check('memory catches up with the actual video cursor', abs(continuous['video_time']-continuous['memory_time']) < .35)
        check('more than the first observation packet is processed', continuous['processed_frames'] > 10)
        check('continuous playback adds real observations', continuous['observations'] > initial['observations'])
        check('continuous playback writes entity history events', continuous['events'] > initial['events'])
        check('historical IDs are reused within the first 76 seconds', bool(continuous['reused_ids']))
        check('camera trajectory grows while video plays', continuous['trajectory_length'] > 10)
        check('camera moves from its initial map position', continuous['camera'] != initial['camera'])
        check('current-period event cards are visible', bool(driver.find_elements(By.CSS_SELECTOR, '#eventList .event')))
        check('all observed video-to-memory lag stays below 8 video seconds', max(s['video_time']-s['memory_time'] for s in samples) < 8)
        driver.execute_script('window.scrollTo(0,0)')
        driver.save_screenshot(str(output/'online-continuous-sync.png'))
        report['continuous'] = {'final': continuous, 'elapsed_seconds': round(time.monotonic()-started,3), 'samples': samples}
        (output/'continuous-validation.json').write_text(json.dumps(report, ensure_ascii=False, indent=2))

        # Simulate a request which receives no response. Playback must stop
        # within a few seconds of video, then expose a bounded timeout.
        block_advance()
        driver.find_element(By.ID, 'playButton').click()
        wait.until(lambda _: driver.execute_script('return window.__syncBlocked.length>0'))
        stall_start = time.monotonic()
        wait.until(lambda _: metrics()['paused'])
        held = metrics()
        check('stalled ingestion automatically pauses the video', held['paused'] and held['busy'])
        check('stalled video does not advance a minute ahead of memory', held['video_time']-held['memory_time'] < 8)
        check('synchronization wait is visible', '等待' in held['sync_text'] or '暂停' in held['sync_text'])
        wait.until(lambda _: metrics()['error'])
        timed_out = metrics()
        report['timeout'] = {'held': held, 'final': timed_out, 'elapsed_seconds': round(time.monotonic()-stall_start,3)}
        check('never-returning request produces a visible timeout', '超时' in timed_out['error_text'])
        check('failed synchronization keeps playback paused', timed_out['paused'] and not timed_out['busy'])
        driver.execute_script('document.getElementById("playbackError").scrollIntoView({block:"center"})')
        error_controls = driver.execute_script('''
          const error=document.getElementById('playbackError'),retry=document.getElementById('retryPlaybackButton');
          const r=error.getBoundingClientRect();
          return {visible:!error.hidden&&r.top>=0&&r.bottom<=innerHeight,
            message:document.getElementById('playbackErrorText').textContent,
            retry:!retry.disabled&&retry.getBoundingClientRect().height>0,
            overlay:document.getElementById('playOverlay').getAttribute('aria-label'),
            play:document.getElementById('playText').textContent};
        ''')
        check('failure reason and retry remain visible beside the scrolled player', error_controls['visible'] and error_controls['retry'] and '超时' in error_controls['message'])
        check('failed playback controls explicitly offer retry', '重试' in error_controls['overlay'] and '重试' in error_controls['play'])
        driver.save_screenshot(str(output/'online-sync-timeout.png'))
        release_advance()
        driver.find_element(By.ID, 'retryPlaybackButton').click()
        wait.until(lambda _: idle() and not metrics()['error'])
        recovered = metrics()
        check('retry resumes memory ingestion at the held video cursor', recovered['memory_time'] >= held['video_time']-.35)

        # Recover a delayed request after the user chooses pause. The finishing
        # request must not restart playback against that explicit choice.
        block_advance()
        if metrics()['paused']:
            driver.find_element(By.ID, 'playButton').click()
        wait.until(lambda _: driver.execute_script('return window.__syncBlocked.length>0'))
        wait.until(lambda _: metrics()['paused'] and metrics()['busy'])
        driver.find_element(By.ID, 'playButton').click()
        cancelled = metrics()
        release_advance()
        wait.until(lambda _: idle())
        after_cancel = metrics()
        time.sleep(1)
        check('manual pause cancels automatic playback recovery', metrics()['paused'] and abs(metrics()['video_time']-after_cancel['video_time']) < .05)
        check('cancelled playback still commits the pending memory update', abs(after_cancel['memory_time']-cancelled['video_time']) < .35)
        report['manual_pause'] = {'cancelled': cancelled, 'after_response': after_cancel}

        # A mutation may commit successfully even though its reply never reaches
        # the browser. Retrying just the cursor would return an empty delta and
        # leave lost entities/map cells invisible. Recovery must reload state.
        before_lost_response = metrics()
        block_advance(commit_response=True)
        driver.execute_script('const v=document.getElementById("video");v.currentTime=120;ONLINE_MEMORY_TEST.queueTime(120,true)')
        wait.until(lambda _: driver.execute_script('return window.__syncCommitted.length>0'))
        expected = driver.execute_async_script('''
          const done=arguments[arguments.length-1];
          const url=String(window.__syncBlocked[0].input).replace('/replay/advance','/state');
          window.__syncRealFetch(url,{cache:'no-store'}).then(r=>r.json()).then(data=>{
            window.__syncExpected=data.state||data.snapshot||data;
            done({counts:window.__syncExpected.counts,time:window.__syncExpected.replay.time,
              entities:window.__syncExpected.entities.length,map_cells:window.__syncExpected.map_cells.length});
          }).catch(error=>done({error:String(error)}));
        ''')
        check('lost-response fixture committed new observations on the server', not expected.get('error') and expected['counts']['observations'] > before_lost_response['observations'])
        check('lost-response fixture withheld the committed delta from the page', metrics()['memory_time'] < 120)
        wait.until(lambda _: metrics()['error'] and not metrics()['busy'])
        release_advance()
        driver.find_element(By.ID, 'playOverlay').click()
        wait.until(lambda _: idle() and not metrics()['error'] and abs(metrics()['memory_time']-120) < .35)
        comparisons = driver.execute_script('''
          const actual=ONLINE_MEMORY_TEST.snapshot,expected=window.__syncExpected;
          const stable=value=>value===null||typeof value!=='object'?JSON.stringify(value):
            Array.isArray(value)?'['+value.map(stable).join(',')+']':
            '{'+Object.keys(value).sort().map(k=>JSON.stringify(k)+':'+stable(value[k])).join(',')+'}';
          const rows=value=>value.map(stable).sort();
          return {counts:stable(actual.counts)===stable(expected.counts),
            entities:stable(rows(actual.entities))===stable(rows(expected.entities)),
            map_cells:stable(rows(actual.map_cells))===stable(rows(expected.map_cells)),
            actual_entities:actual.entities.length,expected_entities:expected.entities.length,
            actual_map_cells:actual.map_cells.length,expected_map_cells:expected.map_cells.length};
        ''')
        check('retry recovers exact counts after a committed response is lost', comparisons['counts'])
        check('retry recovers all entity states after a committed response is lost', comparisons['entities'])
        check('retry recovers map cells after a committed response is lost', comparisons['map_cells'])
        check('lost-response recovery respects the paused video', metrics()['paused'])
        report['lost_response'] = {'server': expected, 'comparisons': comparisons, 'recovered': metrics()}
        check('synchronization cases have no JavaScript errors', not driver.execute_script('return window.__syncErrors'))
        reset()
        report['final_cursor'] = metrics()['memory_time']
        report['count'] = len(checks)
        (output/'sync-validation.json').write_text(json.dumps(report, ensure_ascii=False, indent=2))
        print(json.dumps({k:v for k,v in report.items() if k != 'continuous'},ensure_ascii=False))
        print(json.dumps({'continuous_final':continuous,'continuous_wall_seconds':report['continuous']['elapsed_seconds'],'max_lag':max(s['video_time']-s['memory_time'] for s in samples)},ensure_ascii=False))
    except Exception:
        driver.save_screenshot(str(output/'online-sync-failure.png'))
        try:
            report['failure'] = metrics()
        except Exception as error:
            report['failure'] = str(error)
        report['samples'] = samples
        (output/'sync-failure.json').write_text(json.dumps(report,ensure_ascii=False,indent=2))
        raise
    finally:
        driver.quit()


if __name__ == '__main__':
    main()
