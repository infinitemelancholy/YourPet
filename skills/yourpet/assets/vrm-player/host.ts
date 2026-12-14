import { type FetchResource, parseManifest } from './manifest'
import { PetPlayer } from './player'

interface MountOptions {
  manifest: unknown
  manifestURL: string
  outfit?: string
  fetchResource?: FetchResource
  /** Exact export samples or a step-controlled live preview with transitions. */
  clock?: 'fixed' | 'preview'
}

export async function mount(container: HTMLElement, options: MountOptions): Promise<PetPlayer> {
  const manifest = parseManifest(options.manifest, new URL(options.manifestURL).href)
  const player = new PetPlayer(container, manifest, options.fetchResource ?? fetch, options.clock !== undefined, options.clock !== 'fixed')
  try {
    await player.setOutfit(options.outfit ?? [...manifest.outfits.keys()][0])
    return player
  } catch (failure) {
    player.dispose()
    throw failure
  }
}
