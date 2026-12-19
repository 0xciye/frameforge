use std::path::Path;

use image::{GrayImage, RgbImage, imageops};

use crate::error::{EngineError, EngineResult};
use crate::similarity::rgb_to_gray;

pub const UHD_WIDTH: u32 = 3840;
pub const UHD_HEIGHT: u32 = 2160;

pub struct VideoMetadata {
    pub width: u32,
    pub height: u32,
    pub fps: Option<f64>,
    pub frame_count: Option<u64>,
    pub duration_seconds: Option<f64>,
}

pub fn require_uhd(width: u32, height: u32) -> EngineResult<()> {
    if width > UHD_WIDTH || height > UHD_HEIGHT {
        return Err(EngineError::msg(format!(
            "Video {width}×{height} vượt giới hạn 4K UHD 3840 × 2160 px; chỉ nhận video tối đa 4K UHD."
        )));
    }
    Ok(())
}

/// Converts a region of an NV12 image (full-resolution Y plane, half-resolution interleaved UV plane)
/// to RGB.
///
/// Chroma is upsampled bilinearly using MPEG-2/H.264 chroma siting (co-sited horizontally with even
/// luma columns, centred vertically between luma rows). Nearest-neighbour chroma left 2×2 colour
/// blocks along saturated edges such as Valorant's yellow enemy outline.
#[allow(clippy::too_many_arguments)]
pub fn nv12_to_rgb(
    y_plane: &[u8],
    y_stride: usize,
    uv_plane: &[u8],
    uv_stride: usize,
    plane_width: usize,
    plane_height: usize,
    roi: (usize, usize, usize, usize),
    bt709: bool,
) -> Vec<u8> {
    let (rx, ry, rw, rh) = roi;
    let chroma_w = plane_width.div_ceil(2).max(1);
    let chroma_h = plane_height.div_ceil(2).max(1);
    // Horizontal: even luma columns sit on a chroma sample, odd ones halfway between two.
    let columns: Vec<(usize, usize)> = (0..rw)
        .map(|dx| {
            let x = rx + dx;
            let k = (x / 2).min(chroma_w - 1);
            if x % 2 == 0 {
                (k, k)
            } else {
                (k, (k + 1).min(chroma_w - 1))
            }
        })
        .collect();
    let uv_at = |row: usize, column: usize| -> (i32, i32) {
        let index = row * uv_stride + column * 2;
        if index + 1 < uv_plane.len() {
            (uv_plane[index] as i32, uv_plane[index + 1] as i32)
        } else {
            (128, 128)
        }
    };
    let mut rgb = vec![0u8; rw * rh * 3];
    for dy in 0..rh {
        let y = ry + dy;
        let j = (y / 2).min(chroma_h - 1);
        // Vertical: chroma rows sit between luma rows, so blend the two nearest with weights 3:1 / 1:3.
        let (row_a, row_b, weight_a, weight_b) = if y % 2 == 0 {
            (j.saturating_sub(1), j, 1, 3)
        } else {
            (j, (j + 1).min(chroma_h - 1), 3, 1)
        };
        let luma_row = y * y_stride;
        if luma_row + rx + rw > y_plane.len() {
            break;
        }
        let out = &mut rgb[dy * rw * 3..(dy + 1) * rw * 3];
        for (dx, &(c0, c1)) in columns.iter().enumerate() {
            // Horizontal sums are ×2, vertical weights sum to 4: total scale 8.
            let (ua0, va0) = uv_at(row_a, c0);
            let (ua1, va1) = uv_at(row_a, c1);
            let (ub0, vb0) = uv_at(row_b, c0);
            let (ub1, vb1) = uv_at(row_b, c1);
            let u = (weight_a * (ua0 + ua1) + weight_b * (ub0 + ub1) + 4) >> 3;
            let v = (weight_a * (va0 + va1) + weight_b * (vb0 + vb1) + 4) >> 3;
            let c = (y_plane[luma_row + rx + dx] as i32 - 16).max(0);
            let d = u - 128;
            let e = v - 128;
            let (r, g, b) = if bt709 {
                // Limited-range BT.709 (HD/4K H.264, HEVC, VP9, AV1).
                (
                    (298 * c + 459 * e + 128) >> 8,
                    (298 * c - 55 * d - 136 * e + 128) >> 8,
                    (298 * c + 541 * d + 128) >> 8,
                )
            } else {
                // Limited-range BT.601 (SD).
                (
                    (298 * c + 409 * e + 128) >> 8,
                    (298 * c - 100 * d - 208 * e + 128) >> 8,
                    (298 * c + 516 * d + 128) >> 8,
                )
            };
            out[dx * 3] = r.clamp(0, 255) as u8;
            out[dx * 3 + 1] = g.clamp(0, 255) as u8;
            out[dx * 3 + 2] = b.clamp(0, 255) as u8;
        }
    }
    rgb
}

/// `(x, y, width, height)` in source-frame pixels.
pub type Rect = (u32, u32, u32, u32);

/// CPU copy of (a region of) a decoded frame. Frames are compared on the luma plane alone and only
/// the chosen one is converted to RGB, which keeps scoring every frame of a video affordable.
pub struct RawFrame {
    /// Source position of the first stored pixel.
    origin: (u32, u32),
    pixels: RawPixels,
}

enum RawPixels {
    Nv12 {
        y: Vec<u8>,
        uv: Vec<u8>,
        width: usize,
        height: usize,
        bt709: bool,
    },
    Rgb(RgbImage),
}

impl RawFrame {
    pub fn from_rgb(image: RgbImage, origin: (u32, u32)) -> Self {
        Self {
            origin,
            pixels: RawPixels::Rgb(image),
        }
    }

    /// `rect` grown by the 2 px chroma interpolation needs, on the even coordinates NV12 requires.
    fn nv12_region(rect: Rect, frame: (u32, u32)) -> Rect {
        let (x, y, w, h) = rect;
        let left = x.saturating_sub(2) & !1;
        let top = y.saturating_sub(2) & !1;
        let right = ((x + w + 2).min(frame.0) + 1) & !1;
        let bottom = ((y + h + 2).min(frame.1) + 1) & !1;
        (left, top, right - left, bottom - top)
    }

    /// Copies `width x height` pixels out of NV12 planes whose first byte is the region's corner.
    fn copy_nv12(
        origin: (u32, u32),
        (width, height): (usize, usize),
        (y_plane, uv_plane, stride): (&[u8], &[u8], usize),
        bt709: bool,
    ) -> Self {
        let copy = |plane: &[u8], row_len: usize, rows: usize, fill: u8| {
            let mut out = vec![fill; row_len * rows];
            for (dst, src) in out
                .chunks_exact_mut(row_len)
                .zip(plane.chunks(stride).filter(|row| row.len() >= row_len))
            {
                dst.copy_from_slice(&src[..row_len]);
            }
            out
        };
        Self {
            origin,
            pixels: RawPixels::Nv12 {
                y: copy(y_plane, width, height, 16),
                uv: copy(uv_plane, width.div_ceil(2) * 2, height.div_ceil(2), 128),
                width,
                height,
                bt709,
            },
        }
    }

    /// Brightness of `rect`, as stored in the video (no range expansion).
    pub fn luma(&self, rect: Rect) -> GrayImage {
        let (x, y) = (rect.0 - self.origin.0, rect.1 - self.origin.1);
        match &self.pixels {
            RawPixels::Nv12 {
                y: plane, width, ..
            } => {
                let mut out = Vec::with_capacity((rect.2 * rect.3) as usize);
                for row in y as usize..(y + rect.3) as usize {
                    let start = row * width + x as usize;
                    out.extend_from_slice(&plane[start..start + rect.2 as usize]);
                }
                GrayImage::from_raw(rect.2, rect.3, out).expect("rows cover the rect")
            }
            RawPixels::Rgb(image) => {
                rgb_to_gray(&imageops::crop_imm(image, x, y, rect.2, rect.3).to_image())
            }
        }
    }

    pub fn rgb(&self, rect: Rect) -> RgbImage {
        let (x, y) = (rect.0 - self.origin.0, rect.1 - self.origin.1);
        match &self.pixels {
            RawPixels::Nv12 {
                y: y_plane,
                uv,
                width,
                height,
                bt709,
            } => {
                let local = (x as usize, y as usize, rect.2 as usize, rect.3 as usize);
                let uv_stride = width.div_ceil(2) * 2;
                let rgb = nv12_to_rgb(
                    y_plane, *width, uv, uv_stride, *width, *height, local, *bt709,
                );
                RgbImage::from_raw(rect.2, rect.3, rgb).expect("one RGB pixel per rect pixel")
            }
            RawPixels::Rgb(image) => imageops::crop_imm(image, x, y, rect.2, rect.3).to_image(),
        }
    }
}

#[cfg(windows)]
mod win_mf {
    use std::cell::RefCell;
    use std::ffi::OsStr;
    use std::os::windows::ffi::OsStrExt;
    use std::path::Path;
    use std::sync::OnceLock;

    use image::RgbImage;
    use windows::Win32::Foundation::HMODULE;
    use windows::Win32::Graphics::Direct3D::D3D_DRIVER_TYPE_HARDWARE;
    use windows::Win32::Graphics::Direct3D11::{
        D3D11_BOX, D3D11_CPU_ACCESS_READ, D3D11_CREATE_DEVICE_VIDEO_SUPPORT, D3D11_MAP_READ,
        D3D11_MAPPED_SUBRESOURCE, D3D11_SDK_VERSION, D3D11_TEXTURE2D_DESC, D3D11_USAGE_STAGING,
        D3D11CreateDevice, ID3D11Device, ID3D11DeviceContext, ID3D11Multithread, ID3D11Texture2D,
    };
    use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_NV12, DXGI_SAMPLE_DESC};
    use windows::Win32::Media::MediaFoundation::{
        IMF2DBuffer, IMFAttributes, IMFDXGIBuffer, IMFDXGIDeviceManager, IMFMediaType, IMFSample,
        IMFSourceReader, MF_MT_DEFAULT_STRIDE, MF_MT_FRAME_RATE, MF_MT_FRAME_SIZE,
        MF_MT_MAJOR_TYPE, MF_MT_MINIMUM_DISPLAY_APERTURE, MF_MT_SUBTYPE, MF_PD_DURATION,
        MF_READWRITE_ENABLE_HARDWARE_TRANSFORMS, MF_SOURCE_READER_D3D_MANAGER,
        MF_SOURCE_READER_ENABLE_VIDEO_PROCESSING, MF_SOURCE_READER_FIRST_VIDEO_STREAM,
        MF_SOURCE_READERF_CURRENTMEDIATYPECHANGED, MF_SOURCE_READERF_ENDOFSTREAM, MF_VERSION,
        MFCreateAttributes, MFCreateDXGIDeviceManager, MFCreateMediaType,
        MFCreateSourceReaderFromURL, MFMediaType_Video, MFSTARTUP_NOSOCKET, MFStartup, MFVideoArea,
        MFVideoFormat_NV12, MFVideoFormat_RGB32,
    };
    use windows::Win32::System::Com::StructuredStorage::PROPVARIANT;
    use windows::Win32::System::Com::{COINIT_MULTITHREADED, CoInitializeEx};
    use windows::core::{GUID, Interface, PCWSTR};

    use super::{RawFrame, Rect, VideoMetadata, require_uhd};
    use crate::error::{EngineError, EngineResult};

    const MF_SOURCE_READER_MEDIASOURCE: u32 = 0xFFFFFFFF;
    /// Diagnostic switch to compare against (or fall back to) decoding into system memory.
    const SYSTEM_MEMORY_ENV: &str = "FRAMEFORGE_DECODE_SYSTEM_MEMORY";

    #[derive(Clone, Copy, PartialEq, Eq)]
    enum PixelFormat {
        Nv12,
        Rgb32,
    }

    fn ensure_mf_init() -> EngineResult<()> {
        static INIT: OnceLock<Result<(), String>> = OnceLock::new();
        let res = INIT.get_or_init(|| unsafe {
            let _ = CoInitializeEx(None, COINIT_MULTITHREADED);
            MFStartup(MF_VERSION, MFSTARTUP_NOSOCKET)
                .map_err(|e| format!("Không khởi tạo được Windows Media Foundation: {e}"))
        });
        match res {
            Ok(()) => Ok(()),
            Err(e) => Err(EngineError::msg(e.clone())),
        }
    }

    /// Visible frame size. Decoders report the coded size, which H.264 pads to whole 16 px blocks: a
    /// 1080p video arrives as 1088 rows whose last 8 are not part of the picture.
    fn visible_size(media_type: &IMFMediaType, coded: (u32, u32)) -> (u32, u32) {
        let mut area = MFVideoArea::default();
        let bytes = unsafe {
            std::slice::from_raw_parts_mut(
                (&raw mut area).cast::<u8>(),
                std::mem::size_of::<MFVideoArea>(),
            )
        };
        let read = unsafe { media_type.GetBlob(&MF_MT_MINIMUM_DISPLAY_APERTURE, bytes, None) };
        let (width, height) = (area.Area.cx.max(0) as u32, area.Area.cy.max(0) as u32);
        let at_origin = area.OffsetX.value == 0 && area.OffsetY.value == 0;
        if read.is_ok() && at_origin && width > 0 && height > 0 {
            (width.min(coded.0), height.min(coded.1))
        } else {
            coded
        }
    }

    fn mf_err(context: &str) -> impl Fn(windows::core::Error) -> EngineError + '_ {
        move |e| EngineError::msg(format!("{context}: {e}"))
    }

    /// Decoded frames stay in GPU memory; only the requested region of a selected frame is copied to
    /// the CPU. Decoding into system memory instead copied every 4K frame (~12 MB) to the CPU,
    /// including the frames sampling then skipped.
    struct GpuCopy {
        manager: IMFDXGIDeviceManager,
        context: ID3D11DeviceContext,
        device: ID3D11Device,
        staging: RefCell<Option<(u32, u32, ID3D11Texture2D)>>,
    }

    impl GpuCopy {
        fn create() -> EngineResult<Self> {
            unsafe {
                let mut device = None;
                let mut context = None;
                D3D11CreateDevice(
                    None,
                    D3D_DRIVER_TYPE_HARDWARE,
                    HMODULE::default(),
                    D3D11_CREATE_DEVICE_VIDEO_SUPPORT,
                    None,
                    D3D11_SDK_VERSION,
                    Some(&mut device),
                    None,
                    Some(&mut context),
                )
                .map_err(mf_err("Không tạo được thiết bị Direct3D 11"))?;
                let device: ID3D11Device =
                    device.ok_or_else(|| EngineError::msg("Không có thiết bị Direct3D 11."))?;
                let context: ID3D11DeviceContext =
                    context.ok_or_else(|| EngineError::msg("Không có ngữ cảnh Direct3D 11."))?;
                // Media Foundation decodes on its own threads with this device.
                if let Ok(multithread) = context.cast::<ID3D11Multithread>() {
                    let _ = multithread.SetMultithreadProtected(true);
                }
                let mut token = 0u32;
                let mut manager = None;
                MFCreateDXGIDeviceManager(&mut token, &mut manager)
                    .map_err(mf_err("Không tạo được DXGI device manager"))?;
                let manager: IMFDXGIDeviceManager =
                    manager.ok_or_else(|| EngineError::msg("Không có DXGI device manager."))?;
                manager
                    .ResetDevice(&device, token)
                    .map_err(mf_err("Không gắn được thiết bị Direct3D"))?;
                Ok(Self {
                    manager,
                    context,
                    device,
                    staging: RefCell::new(None),
                })
            }
        }

        fn staging_texture(&self, width: u32, height: u32) -> EngineResult<ID3D11Texture2D> {
            if let Some((w, h, texture)) = self.staging.borrow().as_ref()
                && *w == width
                && *h == height
            {
                return Ok(texture.clone());
            }
            let desc = D3D11_TEXTURE2D_DESC {
                Width: width,
                Height: height,
                MipLevels: 1,
                ArraySize: 1,
                Format: DXGI_FORMAT_NV12,
                SampleDesc: DXGI_SAMPLE_DESC {
                    Count: 1,
                    Quality: 0,
                },
                Usage: D3D11_USAGE_STAGING,
                BindFlags: 0,
                CPUAccessFlags: D3D11_CPU_ACCESS_READ.0 as u32,
                MiscFlags: 0,
            };
            let mut texture = None;
            unsafe {
                self.device
                    .CreateTexture2D(&desc, None, Some(&mut texture))
                    .map_err(mf_err("Không tạo được texture tạm"))?;
            }
            let texture = texture.ok_or_else(|| EngineError::msg("Không có texture tạm."))?;
            *self.staging.borrow_mut() = Some((width, height, texture.clone()));
            Ok(texture)
        }

        /// Copies `roi` (plus the chroma margin) from the decoded NV12 texture.
        fn read_roi(
            &self,
            buffer: &IMFDXGIBuffer,
            frame: (u32, u32),
            roi: Rect,
            bt709: bool,
        ) -> EngineResult<RawFrame> {
            let (left, top, width, height) = RawFrame::nv12_region(roi, frame);
            let (right, bottom) = (left + width, top + height);
            unsafe {
                let mut raw = std::ptr::null_mut();
                buffer
                    .GetResource(&ID3D11Texture2D::IID, &mut raw)
                    .map_err(mf_err("Không lấy được texture frame"))?;
                let source = ID3D11Texture2D::from_raw(raw);
                let subresource = buffer
                    .GetSubresourceIndex()
                    .map_err(mf_err("Không lấy được subresource frame"))?;
                let staging = self.staging_texture(width, height)?;
                let region = D3D11_BOX {
                    left,
                    top,
                    front: 0,
                    right,
                    bottom,
                    back: 1,
                };
                self.context.CopySubresourceRegion(
                    &staging,
                    0,
                    0,
                    0,
                    0,
                    &source,
                    subresource,
                    Some(&region),
                );
                let mut mapped = D3D11_MAPPED_SUBRESOURCE::default();
                self.context
                    .Map(&staging, 0, D3D11_MAP_READ, 0, Some(&mut mapped))
                    .map_err(mf_err("Không đọc được texture tạm"))?;
                let pitch = mapped.RowPitch as usize;
                let luma_len = pitch * height as usize;
                let data =
                    std::slice::from_raw_parts(mapped.pData as *const u8, luma_len + luma_len / 2);
                let copy = RawFrame::copy_nv12(
                    (left, top),
                    (width as usize, height as usize),
                    (&data[..luma_len], &data[luma_len..], pitch),
                    bt709,
                );
                self.context.Unmap(&staging, 0);
                Ok(copy)
            }
        }
    }

    pub struct MfVideoReader {
        reader: IMFSourceReader,
        gpu: Option<GpuCopy>,
        width: u32,
        height: u32,
        stride: i32,
        pixel_format: PixelFormat,
        fps: Option<f64>,
        duration_seconds: Option<f64>,
        frame_count: Option<u64>,
        pending: Option<(f64, u32, u32, IMFSample)>,
    }

    impl MfVideoReader {
        pub fn open(path: &Path) -> EngineResult<Self> {
            ensure_mf_init()?;
            if std::env::var_os(SYSTEM_MEMORY_ENV).is_none()
                && let Ok(gpu) = GpuCopy::create()
                && let Ok(reader) = Self::open_with(path, Some(gpu))
            {
                return Ok(reader);
            }
            Self::open_with(path, None)
        }

        fn open_with(path: &Path, gpu: Option<GpuCopy>) -> EngineResult<Self> {
            let unreadable = || {
                EngineError::msg(
                    "Không mở được video. Tệp có thể hỏng hoặc codec chưa được hỗ trợ.",
                )
            };
            unsafe {
                let mut attrs: Option<IMFAttributes> = None;
                MFCreateAttributes(&mut attrs, 3)
                    .map_err(|e| EngineError::msg(format!("Không mở được video nguồn ({e}).")))?;
                let attrs = attrs.ok_or_else(unreadable)?;
                let _ = attrs.SetUINT32(&MF_READWRITE_ENABLE_HARDWARE_TRANSFORMS, 1);
                match &gpu {
                    Some(gpu) => attrs
                        .SetUnknown(&MF_SOURCE_READER_D3D_MANAGER, &gpu.manager)
                        .map_err(mf_err("Không bật được giải mã trên GPU"))?,
                    // Video processing lets the reader convert formats in system memory; it cannot
                    // be combined with a D3D manager.
                    None => {
                        let _ = attrs.SetUINT32(&MF_SOURCE_READER_ENABLE_VIDEO_PROCESSING, 1);
                    }
                }

                let wide: Vec<u16> = OsStr::new(path.as_os_str())
                    .encode_wide()
                    .chain(std::iter::once(0))
                    .collect();
                let reader = MFCreateSourceReaderFromURL(PCWSTR(wide.as_ptr()), &attrs)
                    .map_err(|_| unreadable())?;

                let stream = MF_SOURCE_READER_FIRST_VIDEO_STREAM.0 as u32;
                let output_type = |subtype: &GUID| -> EngineResult<IMFMediaType> {
                    let media_type: IMFMediaType = MFCreateMediaType()
                        .map_err(mf_err("Không tạo được định dạng giải mã video"))?;
                    media_type
                        .SetGUID(&MF_MT_MAJOR_TYPE, &MFMediaType_Video)
                        .map_err(mf_err("Lỗi cấu hình video"))?;
                    media_type
                        .SetGUID(&MF_MT_SUBTYPE, subtype)
                        .map_err(mf_err("Lỗi cấu hình video"))?;
                    Ok(media_type)
                };
                // NV12 is what decoders produce natively: no conversion for frames that are skipped.
                let pixel_format = if reader
                    .SetCurrentMediaType(stream, None, &output_type(&MFVideoFormat_NV12)?)
                    .is_ok()
                {
                    PixelFormat::Nv12
                } else if gpu.is_some() {
                    return Err(EngineError::msg("Bộ giải mã GPU không xuất NV12."));
                } else {
                    reader
                        .SetCurrentMediaType(stream, None, &output_type(&MFVideoFormat_RGB32)?)
                        .map_err(|_| unreadable())?;
                    PixelFormat::Rgb32
                };

                let current_type = reader
                    .GetCurrentMediaType(stream)
                    .map_err(mf_err("Không đọc được thông số video"))?;
                let frame_size = current_type
                    .GetUINT64(&MF_MT_FRAME_SIZE)
                    .map_err(|_| EngineError::msg("Không đọc được kích thước video."))?;
                let mut width = (frame_size >> 32) as u32;
                let mut height = (frame_size & 0xFFFF_FFFF) as u32;
                if width == 0 || height == 0 {
                    return Err(EngineError::msg("Video không có kích thước hợp lệ."));
                }
                let default_stride = match pixel_format {
                    PixelFormat::Nv12 => width as i32,
                    PixelFormat::Rgb32 => (width * 4) as i32,
                };
                if pixel_format == PixelFormat::Nv12 {
                    (width, height) = visible_size(&current_type, (width, height));
                }
                require_uhd(width, height)?;
                let stride = current_type
                    .GetUINT32(&MF_MT_DEFAULT_STRIDE)
                    .map(|v| v as i32)
                    .unwrap_or(default_stride);

                let fps = current_type
                    .GetUINT64(&MF_MT_FRAME_RATE)
                    .ok()
                    .and_then(|v| {
                        let (num, den) = ((v >> 32) as f64, (v & 0xFFFF_FFFF) as f64);
                        let rate = num / den;
                        (num > 0.0 && den > 0.0 && rate.is_finite() && rate > 0.0).then_some(rate)
                    });
                let duration_seconds = reader
                    .GetPresentationAttribute(MF_SOURCE_READER_MEDIASOURCE, &MF_PD_DURATION)
                    .ok()
                    .and_then(|pv| {
                        let raw: u64 = u64::try_from(&pv).ok()?;
                        (raw > 0).then(|| raw as f64 / 10_000_000.0)
                    });
                let frame_count = match (duration_seconds, fps) {
                    (Some(d), Some(f)) => {
                        let c = (d * f).round();
                        (c.is_finite() && c > 0.0).then_some(c as u64)
                    }
                    _ => None,
                };

                Ok(Self {
                    reader,
                    gpu,
                    width,
                    height,
                    stride,
                    pixel_format,
                    fps,
                    duration_seconds,
                    frame_count,
                    pending: None,
                })
            }
        }

        pub fn metadata(&self) -> VideoMetadata {
            VideoMetadata {
                width: self.width,
                height: self.height,
                fps: self.fps,
                frame_count: self.frame_count,
                duration_seconds: self.duration_seconds,
            }
        }

        /// Media Foundation only seeks to the key frame at or before `seconds`; callers decode
        /// forward from there (see `seek_before` and `read_frame_at`).
        pub fn seek_seconds(&mut self, seconds: f64) -> EngineResult<()> {
            self.pending = None;
            let position = PROPVARIANT::from((seconds.max(0.0) * 10_000_000.0).round() as i64);
            unsafe {
                self.reader
                    .SetCurrentPosition(&GUID::zeroed(), &position)
                    .map_err(|e| EngineError::msg(format!("Không tua được video: {e}")))?;
            }
            Ok(())
        }

        fn half_frame(&self) -> f64 {
            self.fps.map(|f| 0.5 / f).unwrap_or(0.001)
        }

        /// Positions the reader so the next sample is at or before `seconds`, without decoding the
        /// video from the start. Some sources land on a key frame after the request; then retry from
        /// further back, and finally from the start.
        pub fn seek_before(&mut self, seconds: f64) -> EngineResult<()> {
            if seconds <= 0.0 {
                return Ok(());
            }
            let half = self.half_frame();
            for position in [seconds - 1.0, seconds - 10.0, 0.0] {
                self.seek_seconds(position.max(0.0))?;
                let Some(first) = self.read_next_sample()? else {
                    continue;
                };
                if first.0 <= seconds + half || position <= 0.0 {
                    self.pending = Some(first);
                    return Ok(());
                }
            }
            Ok(())
        }

        /// Opportunistically jumps forward toward `target_seconds` when sampling with a large interval.
        /// Returns `Ok(true)` if the reader moved forward without overshooting `target_seconds`,
        /// or `Ok(false)` if the stream's keyframe spacing makes mid-video seeking unhelpful.
        pub fn try_seek_forward(
            &mut self,
            current_seconds: f64,
            target_seconds: f64,
        ) -> EngineResult<bool> {
            let half = self.half_frame();
            let probe = (target_seconds - 0.5).max(current_seconds);
            self.seek_seconds(probe)?;
            let Some(first) = self.read_next_sample()? else {
                return Ok(false);
            };
            if first.0 > current_seconds + 0.5 && first.0 <= target_seconds + half {
                self.pending = Some(first);
                return Ok(true);
            }
            if first.0 > target_seconds + half {
                // Overshot target; seek back to current_seconds so no frames are missed.
                self.seek_before(current_seconds)?;
            } else {
                self.pending = Some(first);
            }
            Ok(false)
        }

        /// The frame shown at `seconds`: seek to the preceding key frame, then decode forward.
        pub fn read_frame_at(&mut self, seconds: f64) -> EngineResult<Option<RgbImage>> {
            self.seek_before(seconds)?;
            let half = self.half_frame();
            let mut last = None;
            while let Some((ts, _, _, sample)) = self.read_next_sample()? {
                if ts + half >= seconds {
                    return self.decode_sample_roi(&sample, None).map(Some);
                }
                last = Some(sample);
            }
            // Past the end: the last frame is the closest.
            match last {
                Some(sample) => self.decode_sample_roi(&sample, None).map(Some),
                None => Ok(None),
            }
        }

        /// Reads the next raw Media Foundation sample without converting pixels yet.
        pub fn read_next_sample(&mut self) -> EngineResult<Option<(f64, u32, u32, IMFSample)>> {
            if let Some(pending) = self.pending.take() {
                return Ok(Some(pending));
            }
            unsafe {
                loop {
                    let mut flags = 0u32;
                    let mut timestamp_100ns = 0i64;
                    let mut sample = None;
                    self.reader
                        .ReadSample(
                            MF_SOURCE_READER_FIRST_VIDEO_STREAM.0 as u32,
                            0,
                            None,
                            Some(&mut flags),
                            Some(&mut timestamp_100ns),
                            Some(&mut sample),
                        )
                        .map_err(|e| EngineError::msg(format!("Lỗi đọc frame video: {e}")))?;

                    if (flags & (MF_SOURCE_READERF_ENDOFSTREAM.0 as u32)) != 0 {
                        return Ok(None);
                    }
                    if (flags & (MF_SOURCE_READERF_CURRENTMEDIATYPECHANGED.0 as u32)) != 0
                        && let Ok(ct) = self
                            .reader
                            .GetCurrentMediaType(MF_SOURCE_READER_FIRST_VIDEO_STREAM.0 as u32)
                    {
                        if let Ok(fs) = ct.GetUINT64(&MF_MT_FRAME_SIZE) {
                            let coded = ((fs >> 32) as u32, (fs & 0xFFFF_FFFF) as u32);
                            (self.width, self.height) = match self.pixel_format {
                                PixelFormat::Nv12 => visible_size(&ct, coded),
                                PixelFormat::Rgb32 => coded,
                            };
                        }
                        if let Ok(st) = ct.GetUINT32(&MF_MT_DEFAULT_STRIDE) {
                            self.stride = st as i32;
                        }
                    }
                    let Some(sample) = sample else {
                        continue;
                    };
                    require_uhd(self.width, self.height)?;
                    let ts = (timestamp_100ns as f64) / 10_000_000.0;
                    return Ok(Some((ts, self.width, self.height, sample)));
                }
            }
        }

        /// Converts an `IMFSample` into an `RgbImage` (full frame or optional `(x0, y0, cw, ch)` ROI).
        pub fn decode_sample_roi(
            &self,
            sample: &IMFSample,
            roi: Option<Rect>,
        ) -> EngineResult<RgbImage> {
            let roi = roi.unwrap_or((0, 0, self.width, self.height));
            Ok(self.copy_sample(sample, roi)?.rgb(roi))
        }

        /// Copies `roi` of a decoded sample to CPU memory, so the decoder can reuse its buffer.
        pub fn copy_sample(&self, sample: &IMFSample, roi: Rect) -> EngineResult<RawFrame> {
            if roi.0 + roi.2 > self.width || roi.1 + roi.3 > self.height || roi.2 == 0 || roi.3 == 0
            {
                return Err(EngineError::msg("Vùng cắt nằm ngoài frame video."));
            }
            match self.pixel_format {
                PixelFormat::Nv12 => {
                    let dxgi = match &self.gpu {
                        Some(_) => unsafe { sample.GetBufferByIndex(0) }
                            .ok()
                            .and_then(|b| b.cast::<IMFDXGIBuffer>().ok()),
                        None => None,
                    };
                    match (&self.gpu, dxgi) {
                        (Some(gpu), Some(buffer)) => {
                            gpu.read_roi(&buffer, (self.width, self.height), roi, self.bt709())
                        }
                        // A software decoder hands back system-memory buffers even with a D3D manager.
                        _ => self.copy_nv12_system(sample, roi),
                    }
                }
                PixelFormat::Rgb32 => {
                    let rgb = self.decode_rgb32_system(sample, roi)?;
                    let image = RgbImage::from_raw(roi.2, roi.3, rgb)
                        .ok_or_else(|| EngineError::msg("Dữ liệu frame không khớp kích thước."))?;
                    Ok(RawFrame::from_rgb(image, (roi.0, roi.1)))
                }
            }
        }

        fn bt709(&self) -> bool {
            self.width >= 1280 || self.height >= 720
        }

        fn copy_nv12_system(&self, sample: &IMFSample, roi: Rect) -> EngineResult<RawFrame> {
            unsafe {
                let buffer = sample.ConvertToContiguousBuffer().map_err(|e| {
                    EngineError::msg(format!("Không truy cập được dữ liệu frame: {e}"))
                })?;
                let (fw, fh) = (self.width as usize, self.height as usize);
                let mut ptr: *mut u8 = std::ptr::null_mut();
                let mut max_len = 0u32;
                let mut cur_len = 0u32;
                buffer
                    .Lock(&mut ptr, Some(&mut max_len), Some(&mut cur_len))
                    .map_err(|e| EngineError::msg(format!("Không khóa được buffer NV12: {e}")))?;
                let slice = std::slice::from_raw_parts(ptr, cur_len as usize);
                let stride = self.stride.unsigned_abs().max(fw as u32) as usize;
                // Detect a padded plane height (e.g. 1088 for 1080p) from the buffer length.
                let expected_unpadded = stride * fh * 3 / 2;
                let uv_base = if slice.len() <= expected_unpadded {
                    stride * fh
                } else {
                    stride * (((slice.len() * 2) / 3) / stride).max(fh)
                };
                let (left, top, width, height) =
                    RawFrame::nv12_region(roi, (self.width, self.height));
                let (left_px, top_px) = (left as usize, top as usize);
                let tail = |start: usize| slice.get(start..).unwrap_or_default();
                let luma_end = uv_base.min(slice.len());
                let luma_start = (top_px * stride + left_px).min(luma_end);
                let copy = RawFrame::copy_nv12(
                    (left, top),
                    (width as usize, height as usize),
                    (
                        &slice[luma_start..luma_end],
                        tail(uv_base + top_px / 2 * stride + left_px),
                        stride,
                    ),
                    self.bt709(),
                );
                let _ = buffer.Unlock();
                Ok(copy)
            }
        }

        fn decode_rgb32_system(
            &self,
            sample: &IMFSample,
            roi: (u32, u32, u32, u32),
        ) -> EngineResult<Vec<u8>> {
            unsafe {
                let buffer = sample.ConvertToContiguousBuffer().map_err(|e| {
                    EngineError::msg(format!("Không truy cập được dữ liệu frame: {e}"))
                })?;
                let (fw, fh) = (self.width as usize, self.height as usize);
                let (rx, ry, rw, rh) = (
                    roi.0 as usize,
                    roi.1 as usize,
                    roi.2 as usize,
                    roi.3 as usize,
                );
                let mut rgb = vec![0u8; rw * rh * 3];
                let copy_row = |row: &[u8], dst: &mut [u8]| {
                    for (src_px, dst_px) in row.chunks_exact(4).zip(dst.chunks_exact_mut(3)) {
                        dst_px[0] = src_px[2];
                        dst_px[1] = src_px[1];
                        dst_px[2] = src_px[0];
                    }
                };
                if let Ok(buf2d) = buffer.cast::<IMF2DBuffer>() {
                    let mut scanline0: *mut u8 = std::ptr::null_mut();
                    let mut pitch: i32 = 0;
                    buf2d
                        .Lock2D(&mut scanline0, &mut pitch)
                        .map_err(|e| EngineError::msg(format!("Không khóa được buffer 2D: {e}")))?;
                    let stride_abs = pitch.unsigned_abs() as usize;
                    for dy in 0..rh {
                        let y = ry + dy;
                        let row_ptr = if pitch >= 0 {
                            scanline0.add(y * stride_abs + rx * 4)
                        } else {
                            scanline0.sub(y * stride_abs).add(rx * 4)
                        };
                        copy_row(
                            std::slice::from_raw_parts(row_ptr, rw * 4),
                            &mut rgb[dy * rw * 3..(dy + 1) * rw * 3],
                        );
                    }
                    let _ = buf2d.Unlock2D();
                } else {
                    let mut ptr: *mut u8 = std::ptr::null_mut();
                    let mut max_len = 0u32;
                    let mut cur_len = 0u32;
                    buffer
                        .Lock(&mut ptr, Some(&mut max_len), Some(&mut cur_len))
                        .map_err(|e| {
                            EngineError::msg(format!("Không khóa được buffer frame: {e}"))
                        })?;
                    let slice = std::slice::from_raw_parts(ptr, cur_len as usize);
                    let stride_abs = self.stride.unsigned_abs().max((fw * 4) as u32) as usize;
                    let bottom_up = self.stride < 0;
                    for dy in 0..rh {
                        let y = ry + dy;
                        let src_y = if bottom_up { fh - 1 - y } else { y };
                        let row_start = src_y * stride_abs + rx * 4;
                        if row_start + rw * 4 > slice.len() {
                            break;
                        }
                        copy_row(
                            &slice[row_start..row_start + rw * 4],
                            &mut rgb[dy * rw * 3..(dy + 1) * rw * 3],
                        );
                    }
                    let _ = buffer.Unlock();
                }
                Ok(rgb)
            }
        }

        pub fn read_next(&mut self) -> EngineResult<Option<(f64, RgbImage)>> {
            let Some((ts, _, _, sample)) = self.read_next_sample()? else {
                return Ok(None);
            };
            let img = self.decode_sample_roi(&sample, None)?;
            Ok(Some((ts, img)))
        }
    }
}

#[cfg(windows)]
pub use win_mf::MfVideoReader as VideoReader;

#[cfg(not(windows))]
pub struct VideoReader;

#[cfg(not(windows))]
impl VideoReader {
    pub fn open(_path: &Path) -> EngineResult<Self> {
        Err(EngineError::msg(
            "FrameForge chỉ hỗ trợ giải mã video trên Windows.",
        ))
    }
    pub fn metadata(&self) -> VideoMetadata {
        unreachable!()
    }
    pub fn read_next(&mut self) -> EngineResult<Option<(f64, RgbImage)>> {
        unreachable!()
    }
}

/// The frame at `frame_index` (counted at the stream's frame rate), decoded exactly rather than the
/// key frame Media Foundation lands on when seeking.
pub fn read_video_frame(path: &Path, frame_index: u64) -> EngineResult<RgbImage> {
    let mut reader = VideoReader::open(path)?;
    let meta = reader.metadata();
    let frame = match meta.fps {
        Some(fps) if frame_index > 0 => reader.read_frame_at(frame_index as f64 / fps)?,
        Some(_) => reader.read_next()?.map(|(_, frame)| frame),
        None => {
            let mut last = None;
            for i in 0..=frame_index {
                match reader.read_next_sample()? {
                    Some((_, _, _, sample)) => {
                        if i == frame_index {
                            last = Some(sample);
                            break;
                        }
                        last = Some(sample);
                    }
                    None => break,
                }
            }
            match last {
                Some(sample) => Some(reader.decode_sample_roi(&sample, None)?),
                None => None,
            }
        }
    };
    frame
        .ok_or_else(|| EngineError::msg(format!("Không đọc được frame {frame_index} trong video.")))
}

#[cfg(test)]
mod tests {
    use super::nv12_to_rgb;

    fn plane(width: usize, height: usize, y: u8, u: u8, v: u8) -> (Vec<u8>, Vec<u8>) {
        (
            vec![y; width * height],
            [u, v].repeat(width.div_ceil(2) * height.div_ceil(2)),
        )
    }

    #[test]
    fn flat_colour_converts_exactly_with_bt709_limited_range() {
        let (y, uv) = plane(8, 8, 235, 128, 128);
        let rgb = nv12_to_rgb(&y, 8, &uv, 8, 8, 8, (0, 0, 8, 8), true);
        assert!(
            rgb.iter().all(|&value| value == 255),
            "limited-range white is RGB white"
        );
        let (y, uv) = plane(8, 8, 16, 128, 128);
        assert!(
            nv12_to_rgb(&y, 8, &uv, 8, 8, 8, (2, 2, 4, 4), true)
                .iter()
                .all(|&value| value == 0)
        );
    }

    #[test]
    fn chroma_is_interpolated_between_samples() {
        // Two chroma columns: left neutral, right strongly red. Luma column 1 sits halfway between.
        let width = 4;
        let height = 2;
        let y = vec![126u8; width * height];
        let uv = vec![128, 128, 128, 240];
        let rgb = nv12_to_rgb(&y, width, &uv, width, width, height, (0, 0, width, 1), true);
        let red = |x: usize| rgb[x * 3];
        assert!(
            red(0) < red(1) && red(1) < red(2),
            "red rises across the edge instead of jumping"
        );
        // Column 2 sits on the red sample and column 3 is clamped to it at the right border.
        assert_eq!(red(2), red(3));
    }

    #[test]
    fn roi_matches_the_same_pixels_of_a_full_conversion() {
        let width = 16;
        let height = 12;
        let y: Vec<u8> = (0..width * height)
            .map(|i| (16 + (i * 7) % 200) as u8)
            .collect();
        let uv: Vec<u8> = (0..width * height / 2)
            .map(|i| (60 + (i * 13) % 130) as u8)
            .collect();
        let full = nv12_to_rgb(
            &y,
            width,
            &uv,
            width,
            width,
            height,
            (0, 0, width, height),
            true,
        );
        let (rx, ry, rw, rh) = (3, 5, 7, 4);
        let roi = nv12_to_rgb(&y, width, &uv, width, width, height, (rx, ry, rw, rh), true);
        for dy in 0..rh {
            let full_row = &full[((ry + dy) * width + rx) * 3..((ry + dy) * width + rx + rw) * 3];
            assert_eq!(&roi[dy * rw * 3..(dy + 1) * rw * 3], full_row);
        }
    }
}
