import './style.css'
import { loadManifest } from './manifest'
import { PetPlayer, type PlayerSnapshot } from './player'

const params = new URLSearchParams(location.search)
const stage = document.querySelector<HTMLElement>('#stage')!
const controls = document.querySelector<HTMLFormElement>('#controls')!
const pets = document.querySelector<HTMLSelectElement>('#pet')!
const outfits = document.querySelector<HTMLSelectElement>('#outfit')!
const actions = document.querySelector<HTMLSelectElement>('#action')!
const status = document.querySelector<HTMLOutputElement>('#status')!
let player: PetPlayer
let showWardrobe: (id: string) => void

document.body.classList.toggle('embedded', params.get('embedded') === '1')
status.textContent = 'Loading pet…'
controls.querySelectorAll('button, select').forEach(element => { element.setAttribute('disabled', '') })

function showError(failure: unknown): void {
  status.textContent = failure instanceof Error ? failure.message : String(failure)
}

function callWithStatus(operation: Promise<void>): void {
  operation.catch(showError)
}

stage.addEventListener('petplayerstate', event => {
  const state = (event as CustomEvent<PlayerSnapshot>).detail
  status.textContent = state.actionId ? `Playing ${actions.selectedOptions[0]?.text ?? state.actionId}` : 'Idle'
  if (state.outfitId) showWardrobe(state.outfitId)
  if (state.actionId) actions.value = state.actionId
})

const ready = (async () => {
  const manifestPath = params.get('manifest')
  if (!manifestPath) throw new Error('Provide a pet manifest with the manifest URL parameter')
  const manifest = await loadManifest(new URL(manifestPath, location.href))
  const lastWorn = new Map<string, string>()
  const owners = new Map<string, (typeof manifest.pets)[number]>()
  for (const pet of manifest.pets) {
    pets.add(new Option(pet.label, pet.id))
    for (const key of pet.outfits) owners.set(key, pet)
    lastWorn.set(pet.id, pet.outfits[0])
  }
  pets.parentElement!.hidden = manifest.pets.length < 2
  showWardrobe = id => {
    const pet = owners.get(id)
    if (pet) {
      pets.value = pet.id
      lastWorn.set(pet.id, id)
    }
    if (outfits.dataset.owner !== (pet?.id ?? '')) {
      outfits.dataset.owner = pet?.id ?? ''
      outfits.replaceChildren()
      for (const key of pet?.outfits ?? manifest.outfits.keys()) {
        outfits.add(new Option(manifest.outfits.get(key)!.label, key))
      }
    }
    outfits.value = id
  }
  pets.addEventListener('change', () => callWithStatus(api.setOutfit(lastWorn.get(pets.value)!)))
  manifest.actions.forEach(({ label }, id) => actions.add(new Option(label, id)))
  player = new PetPlayer(stage, manifest, fetch, params.get('clock') === 'fixed')
  await player.setOutfit(params.get('outfit') ?? [...manifest.outfits.keys()][0])
  pets.disabled = false
  const action = params.get('action')
  if (action) await player.play(action)
  outfits.disabled = false
  actions.disabled = manifest.actions.size === 0
  controls.querySelectorAll('button').forEach(button => { button.disabled = actions.disabled })
})()

ready.catch(failure => {
  player?.dispose()
  showError(failure)
})

const api = {
  ready,
  snapshot: () => player?.snapshot(),
  setOutfit: (id: string) => ready.then(async () => {
    pets.disabled = outfits.disabled = true
    try {
      await player.setOutfit(id)
    } finally {
      showWardrobe(player.snapshot().outfitId!)
      pets.disabled = outfits.disabled = false
    }
  }),
  play: (id: string) => ready.then(() => player.play(id)),
  stop: () => ready.then(() => player.stop()),
  setView: (yawDegrees: number) => player.setView(yawDegrees),
  step: (seconds: number) => player.step(seconds),
  capture: () => player.capture(),
  dispose: () => player?.dispose(),
}
Object.assign(window, { petPlayer: api })

outfits.addEventListener('change', () => callWithStatus(api.setOutfit(outfits.value)))
controls.addEventListener('submit', event => {
  event.preventDefault()
  callWithStatus(api.play(actions.value))
})
document.querySelector('#stop')?.addEventListener('click', () => callWithStatus(api.stop()))
